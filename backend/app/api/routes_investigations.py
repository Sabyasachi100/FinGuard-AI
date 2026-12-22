"""Fraud Investigation Center API routes."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from app.agents.workflow import run_and_persist_investigation
from app.core.security import get_optional_user
from app.database.session import get_db
from app.models.entities import (
    AgentExecutionLog,
    Investigation,
    InvestigationEvidence,
    Transaction,
    User,
)
from app.schemas.api_schemas import CreateInvestigationRequest, UpdateInvestigationStatusRequest
from app.services.audit import write_audit_log

router = APIRouter(prefix="/api/investigations", tags=["investigations"])


def _serialize_investigation_summary(inv: Investigation) -> dict:
    tx = inv.transaction
    return {
        "investigation_id": inv.investigation_id,
        "transaction_id": tx.transaction_id if tx else None,
        "amount": float(tx.amount) if tx else None,
        "tx_type": tx.tx_type if tx else None,
        "origin_account_id": tx.origin_account_id if tx else None,
        "status": inv.status,
        "fraud_probability": inv.fraud_probability,
        "anomaly_score": inv.anomaly_score,
        "behavioral_score": inv.behavioral_score,
        "graph_score": inv.graph_score,
        "composite_risk_score": inv.composite_risk_score,
        "risk_category": inv.risk_category,
        "uncertainty_level": inv.uncertainty_level,
        "llm_mode": inv.llm_mode,
        "summary": inv.summary,
        "created_at": inv.created_at.isoformat(),
        "updated_at": inv.updated_at.isoformat(),
    }


@router.get("")
def list_investigations(
    status_filter: Optional[str] = Query(default=None, alias="status"),
    risk_category: Optional[str] = Query(default=None),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=25, ge=5, le=100),
    db: Session = Depends(get_db),
):
    q = db.query(Investigation).join(Transaction)
    if status_filter and status_filter != "ALL":
        q = q.filter(Investigation.status == status_filter)
    if risk_category and risk_category.upper() in ("LOW", "MEDIUM", "HIGH"):
        q = q.filter(Investigation.risk_category == risk_category.upper())
    q = q.order_by(Investigation.updated_at.desc(), Investigation.composite_risk_score.desc())

    total = int(q.count())
    rows = q.offset((page - 1) * page_size).limit(page_size).all()
    return {
        "items": [_serialize_investigation_summary(inv) for inv in rows],
        "total": total,
        "page": page,
        "page_size": page_size,
    }


@router.post("", status_code=status.HTTP_201_CREATED)
def create_investigation(
    payload: CreateInvestigationRequest,
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(get_optional_user),
):
    try:
        inv = run_and_persist_investigation(
            db,
            transaction_id=payload.transaction_id.strip(),
            assigned_user_id=user.id if user else None,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    write_audit_log(
        db,
        action="INVESTIGATION_CREATED",
        resource_type="investigation",
        resource_id=inv.investigation_id,
        user=user,
        details={"transaction_id": payload.transaction_id, "risk_category": inv.risk_category, "llm_mode": inv.llm_mode},
    )
    return _serialize_investigation_detail(inv, db)


def _serialize_investigation_detail(inv: Investigation, db: Session) -> dict:
    tx = inv.transaction
    evidence = (
        db.query(InvestigationEvidence)
        .filter(InvestigationEvidence.investigation_ref_id == inv.id)
        .order_by(InvestigationEvidence.id.asc())
        .all()
    )
    logs = (
        db.query(AgentExecutionLog)
        .filter(AgentExecutionLog.investigation_ref_id == inv.id)
        .order_by(AgentExecutionLog.id.asc())
        .all()
    )
    return {
        **_serialize_investigation_summary(inv),
        "missing_signals": inv.missing_signals or [],
        "supporting_evidence": inv.supporting_evidence or [],
        "contradictory_evidence": inv.contradictory_evidence or [],
        "recommended_next_steps": inv.recommended_next_steps or [],
        "uncertainty_notes": inv.uncertainty_notes,
        "reviewer_notes": inv.reviewer_notes,
        "risk_breakdown": inv.risk_breakdown or {},
        "behavioral_findings": inv.behavioral_findings or {},
        "graph_findings": inv.graph_findings or {},
        "policy_citations": inv.policy_citations or [],
        "workflow_trace": inv.workflow_trace or [],
        "transaction": (
            {
                "transaction_id": tx.transaction_id,
                "step": tx.step,
                "timestamp": tx.timestamp.isoformat() if tx.timestamp else None,
                "tx_type": tx.tx_type,
                "amount": float(tx.amount),
                "origin_account_id": tx.origin_account_id,
                "dest_id": tx.merchant_id or tx.dest_account_id,
                "oldbalance_org": float(tx.oldbalance_org),
                "newbalance_orig": float(tx.newbalance_orig),
                "oldbalance_dest": float(tx.oldbalance_dest),
                "newbalance_dest": float(tx.newbalance_dest),
                "location": tx.location,
                "device_id": tx.device_id,
                "ip_address": tx.ip_address,
                "is_fraud_label": tx.is_fraud_label,
                "is_synthetic_enrichment": bool(tx.is_synthetic_enrichment),
            }
            if tx
            else None
        ),
        "evidence_items": [
            {
                "id": e.id,
                "source_agent": e.source_agent,
                "evidence_type": e.evidence_type,
                "stance": e.stance,
                "title": e.title,
                "detail": e.detail,
                "confidence": e.confidence,
                "reference_id": e.reference_id,
                "payload": e.payload,
            }
            for e in evidence
        ],
        "agent_logs": [
            {
                "id": l.id,
                "run_id": l.run_id,
                "agent_name": l.agent_name,
                "status": l.status,
                "duration_ms": l.duration_ms,
                "attempt": l.attempt,
                "tool_calls": l.tool_calls or [],
                "output_summary": l.output_summary,
                "error_message": l.error_message,
                "executed_at": l.executed_at.isoformat(),
            }
            for l in logs
        ],
    }


@router.get("/{investigation_id}")
def get_investigation(investigation_id: str, db: Session = Depends(get_db)):
    inv = (
        db.query(Investigation)
        .filter(Investigation.investigation_id == investigation_id.strip())
        .first()
    )
    if not inv:
        raise HTTPException(status_code=404, detail=f"Investigation '{investigation_id}' not found.")
    return _serialize_investigation_detail(inv, db)


@router.patch("/{investigation_id}/status")
def update_investigation_status(
    investigation_id: str,
    payload: UpdateInvestigationStatusRequest,
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(get_optional_user),
):
    inv = (
        db.query(Investigation)
        .filter(Investigation.investigation_id == investigation_id.strip())
        .first()
    )
    if not inv:
        raise HTTPException(status_code=404, detail=f"Investigation '{investigation_id}' not found.")

    prev_status = inv.status
    inv.status = payload.status
    if payload.reviewer_notes is not None:
        inv.reviewer_notes = payload.reviewer_notes
    if user:
        inv.assigned_user_id = user.id
    if inv.transaction:
        inv.transaction.investigation_status = payload.status
    db.commit()
    db.refresh(inv)

    write_audit_log(
        db,
        action="INVESTIGATION_STATUS_UPDATED",
        resource_type="investigation",
        resource_id=inv.investigation_id,
        user=user,
        details={"previous_status": prev_status, "new_status": payload.status},
    )
    return _serialize_investigation_detail(inv, db)
