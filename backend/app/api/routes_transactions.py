"""Transaction Explorer, Detail, Single Prediction & Batch Prediction routes."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import asc, desc, or_
from sqlalchemy.orm import Session

from app.core.security import get_optional_user
from app.database.session import get_db
from app.ml.predictor import get_prediction_service
from app.models.entities import (
    Account,
    AnomalyResult,
    Investigation,
    Merchant,
    ModelPrediction,
    ModelVersion,
    Transaction,
    User,
)
from app.schemas.api_schemas import BatchPredictRequest, TransactionPredictRequest
from app.services.audit import write_audit_log
from app.services.risk_scoring import compute_composite_risk

router = APIRouter(prefix="/api/transactions", tags=["transactions"])


def _serialize_tx_summary(r: Transaction) -> dict:
    return {
        "transaction_id": r.transaction_id,
        "step": r.step,
        "timestamp": r.timestamp.isoformat() if r.timestamp else None,
        "origin_account_id": r.origin_account_id,
        "merchant_id": r.merchant_id,
        "dest_account_id": r.dest_account_id,
        "dest_id": r.merchant_id or r.dest_account_id,
        "amount": float(r.amount),
        "tx_type": r.tx_type,
        "location": r.location,
        "fraud_probability": r.latest_fraud_prob,
        "anomaly_score": r.latest_anomaly_score,
        "risk_score": r.latest_risk_score,
        "risk_level": r.latest_risk_level,
        "investigation_status": r.investigation_status,
        "is_fraud_label": r.is_fraud_label,
        "is_synthetic_enrichment": bool(r.is_synthetic_enrichment),
    }


@router.get("")
def list_transactions(
    search: Optional[str] = Query(default=None),
    risk_level: Optional[str] = Query(default=None),
    tx_type: Optional[str] = Query(default=None),
    status_filter: Optional[str] = Query(default=None, alias="status"),
    start_date: Optional[str] = Query(default=None),
    end_date: Optional[str] = Query(default=None),
    sort_by: str = Query(default="timestamp"),
    sort_dir: str = Query(default="desc"),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=25, ge=5, le=100),
    db: Session = Depends(get_db),
):
    q = db.query(Transaction)

    if search:
        like = f"%{search.strip()}%"
        q = q.filter(
            or_(
                Transaction.transaction_id.ilike(like),
                Transaction.origin_account_id.ilike(like),
                Transaction.dest_account_id.ilike(like),
                Transaction.merchant_id.ilike(like),
                Transaction.location.ilike(like),
            )
        )
    if risk_level and risk_level.upper() in ("LOW", "MEDIUM", "HIGH"):
        q = q.filter(Transaction.latest_risk_level == risk_level.upper())
    if tx_type and tx_type.upper() != "ALL":
        q = q.filter(Transaction.tx_type == tx_type.upper())
    if status_filter and status_filter.upper() != "ALL":
        q = q.filter(Transaction.investigation_status == status_filter)
    if start_date:
        try:
            q = q.filter(Transaction.timestamp >= datetime.fromisoformat(start_date.replace("Z", "+00:00")))
        except ValueError:
            pass
    if end_date:
        try:
            q = q.filter(Transaction.timestamp <= datetime.fromisoformat(end_date.replace("Z", "+00:00")))
        except ValueError:
            pass

    sort_map = {
        "timestamp": Transaction.timestamp,
        "amount": Transaction.amount,
        "fraud_probability": Transaction.latest_fraud_prob,
        "risk_score": Transaction.latest_risk_score,
        "transaction_id": Transaction.transaction_id,
        "tx_type": Transaction.tx_type,
        "risk_level": Transaction.latest_risk_level,
    }
    col = sort_map.get(sort_by, Transaction.timestamp)
    order_expr = asc(col) if sort_dir.lower() == "asc" else desc(col)
    q = q.order_by(order_expr.nullslast(), Transaction.id.desc())

    total = int(q.count())
    items = q.offset((page - 1) * page_size).limit(page_size).all()

    return {
        "items": [_serialize_tx_summary(r) for r in items],
        "total": total,
        "page": page,
        "page_size": page_size,
        "total_pages": max(1, (total + page_size - 1) // page_size),
    }


@router.get("/{transaction_id}")
def get_transaction_detail(transaction_id: str, db: Session = Depends(get_db)):
    tx = db.query(Transaction).filter(Transaction.transaction_id == transaction_id.strip()).first()
    if not tx:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Transaction '{transaction_id}' not found.")

    latest_pred = (
        db.query(ModelPrediction)
        .filter(ModelPrediction.transaction_ref_id == tx.id)
        .order_by(ModelPrediction.predicted_at.desc())
        .first()
    )
    latest_anom = (
        db.query(AnomalyResult)
        .filter(AnomalyResult.transaction_ref_id == tx.id)
        .order_by(AnomalyResult.evaluated_at.desc())
        .first()
    )
    investigations = (
        db.query(Investigation)
        .filter(Investigation.transaction_ref_id == tx.id)
        .order_by(Investigation.created_at.desc())
        .all()
    )
    origin_acct = db.query(Account).filter(Account.account_id == tx.origin_account_id).first()
    merchant = db.query(Merchant).filter(Merchant.merchant_id == tx.merchant_id).first() if tx.merchant_id else None

    # Compute fresh SHAP explanation if missing on stored prediction
    explanation = None
    if latest_pred and latest_pred.top_contributions:
        explanation = {
            "method": latest_pred.explanation_method,
            "top_contributions": latest_pred.top_contributions,
            "disclaimer": "Model feature attributions show statistical correlation, not causal intent.",
        }
    else:
        svc = get_prediction_service()
        if svc.is_loaded:
            try:
                live = svc.predict_single(
                    {
                        "step": tx.step,
                        "timestamp": tx.timestamp.isoformat() if tx.timestamp else None,
                        "tx_type": tx.tx_type,
                        "amount": tx.amount,
                        "origin_account_id": tx.origin_account_id,
                        "oldbalance_org": tx.oldbalance_org,
                        "newbalance_orig": tx.newbalance_orig,
                        "dest_account_id": tx.dest_account_id,
                        "merchant_id": tx.merchant_id,
                        "oldbalance_dest": tx.oldbalance_dest,
                        "newbalance_dest": tx.newbalance_dest,
                    },
                    include_explanation=True,
                )
                explanation = live.get("explanation")
            except Exception:
                explanation = None

    # Related transactions from same origin account
    related_txs = (
        db.query(Transaction)
        .filter(Transaction.origin_account_id == tx.origin_account_id, Transaction.id != tx.id)
        .order_by(Transaction.step.desc())
        .limit(8)
        .all()
    )

    return {
        "transaction": {
            **_serialize_tx_summary(tx),
            "oldbalance_org": float(tx.oldbalance_org),
            "newbalance_orig": float(tx.newbalance_orig),
            "oldbalance_dest": float(tx.oldbalance_dest),
            "newbalance_dest": float(tx.newbalance_dest),
            "device_id": tx.device_id,
            "ip_address": tx.ip_address,
            "fraud_pattern": tx.fraud_pattern,
            "dataset_split": tx.dataset_split,
            "dataset_version": tx.dataset_version,
            "extracted_features": tx.extracted_features or {},
        },
        "prediction": (
            {
                "model_version_tag": latest_pred.model_version_tag,
                "fraud_probability": latest_pred.fraud_probability,
                "predicted_class": latest_pred.predicted_class,
                "decision_threshold": latest_pred.decision_threshold,
                "risk_category": latest_pred.risk_category,
                "composite_risk_score": latest_pred.composite_risk_score,
                "latency_ms": latest_pred.latency_ms,
                "predicted_at": latest_pred.predicted_at.isoformat(),
            }
            if latest_pred
            else None
        ),
        "explanation": explanation,
        "anomaly": (
            {
                "detector_name": latest_anom.detector_name,
                "raw_decision_score": latest_anom.raw_decision_score,
                "normalized_anomaly_score": latest_anom.normalized_anomaly_score,
                "is_anomaly": latest_anom.is_anomaly,
                "classification": latest_anom.classification,
                "contributing_signals": latest_anom.contributing_signals or [],
            }
            if latest_anom
            else None
        ),
        "origin_account": (
            {
                "account_id": origin_acct.account_id,
                "account_type": origin_acct.account_type,
                "home_location": origin_acct.home_location,
                "total_sent_count": origin_acct.total_sent_count,
                "total_sent_amount": origin_acct.total_sent_amount,
                "avg_tx_amount": origin_acct.avg_tx_amount,
            }
            if origin_acct
            else None
        ),
        "merchant": (
            {
                "merchant_id": merchant.merchant_id,
                "category": merchant.category,
                "location": merchant.location,
                "transaction_count": merchant.transaction_count,
                "total_volume": merchant.total_volume,
            }
            if merchant
            else None
        ),
        "related_transactions": [_serialize_tx_summary(r) for r in related_txs],
        "investigations": [
            {
                "investigation_id": inv.investigation_id,
                "status": inv.status,
                "composite_risk_score": inv.composite_risk_score,
                "risk_category": inv.risk_category,
                "llm_mode": inv.llm_mode,
                "summary": inv.summary,
                "created_at": inv.created_at.isoformat(),
            }
            for inv in investigations
        ],
    }


@router.post("/predict")
def predict_transaction(
    payload: TransactionPredictRequest,
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(get_optional_user),
):
    svc = get_prediction_service()
    if not svc.is_loaded and not svc.load():
        raise HTTPException(status_code=503, detail="ML model bundle is not loaded. Train models first.")

    tx_dict = payload.model_dump(by_alias=True)
    result = svc.predict_single(tx_dict, include_explanation=True)

    # Composite preliminary risk (without graph enrichment for ad-hoc payload)
    risk = compute_composite_risk(
        ml_probability=result["fraud_probability"],
        anomaly_score=result["anomaly"]["normalized_anomaly_score"],
        behavioral_score=None,
        graph_score=None,
        prior_tx_count=int(result["extracted_features"].get("acct_tx_count_prior", 0)),
    )
    result["composite_risk"] = risk
    result["note"] = "Ad-hoc prediction executed using trained model bundle; no account action performed."
    write_audit_log(
        db,
        action="TRANSACTION_PREDICT",
        resource_type="transaction",
        resource_id=payload.transaction_id or "ad_hoc",
        user=user,
        details={"fraud_probability": result["fraud_probability"], "model_version": result["model_version"]},
    )
    return result


@router.post("/batch-predict")
def batch_predict_transactions(
    payload: BatchPredictRequest,
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(get_optional_user),
):
    svc = get_prediction_service()
    if not svc.is_loaded and not svc.load():
        raise HTTPException(status_code=503, detail="ML model bundle is not loaded. Train models first.")

    rows = [t.model_dump(by_alias=True) for t in payload.transactions]
    for idx, r in enumerate(rows):
        if not r.get("timestamp"):
            r["timestamp"] = datetime.now(timezone.utc).isoformat()
    df = pd.DataFrame(rows)
    batch_res = svc.predict_batch(df, causal_roll_forward=True)
    write_audit_log(
        db,
        action="TRANSACTION_BATCH_PREDICT",
        resource_type="batch",
        resource_id=f"{len(rows)}_records",
        user=user,
        details={"model_version": batch_res["model_version"], "count": len(rows)},
    )
    return batch_res
