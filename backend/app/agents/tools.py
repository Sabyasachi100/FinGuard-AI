"""Validated backend tools invoked by FinGuard AI LangGraph agents and chat assistant."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from sqlalchemy.orm import Session

from app.graph.engine import get_graph_engine
from app.ml.predictor import get_prediction_service
from app.models.entities import AnomalyResult, Investigation, ModelPrediction, Transaction
from app.rag.pipeline import get_rag_pipeline

logger = logging.getLogger("finguard.agent_tools")


def get_transaction_details(db: Session, transaction_id: str) -> dict[str, Any]:
    tx = db.query(Transaction).filter(Transaction.transaction_id == transaction_id.strip().upper()).first()
    if not tx:
        # Try case-insensitive exact match fallback
        tx = db.query(Transaction).filter(Transaction.transaction_id == transaction_id.strip()).first()
    if not tx:
        return {"found": False, "transaction_id": transaction_id, "error": "Transaction not found."}

    return {
        "found": True,
        "id": tx.id,
        "transaction_id": tx.transaction_id,
        "step": int(tx.step),
        "timestamp": tx.timestamp.isoformat() if tx.timestamp else None,
        "tx_type": tx.tx_type,
        "amount": float(tx.amount),
        "origin_account_id": tx.origin_account_id,
        "dest_account_id": tx.dest_account_id,
        "merchant_id": tx.merchant_id,
        "oldbalance_org": float(tx.oldbalance_org),
        "newbalance_orig": float(tx.newbalance_orig),
        "oldbalance_dest": float(tx.oldbalance_dest),
        "newbalance_dest": float(tx.newbalance_dest),
        "location": tx.location,
        "device_id": tx.device_id,
        "ip_address": tx.ip_address,
        "is_synthetic_enrichment": bool(tx.is_synthetic_enrichment),
        "is_fraud_label": tx.is_fraud_label,
        "latest_fraud_prob": tx.latest_fraud_prob,
        "latest_anomaly_score": tx.latest_anomaly_score,
        "latest_risk_score": tx.latest_risk_score,
        "latest_risk_level": tx.latest_risk_level,
        "investigation_status": tx.investigation_status,
        "extracted_features": tx.extracted_features,
    }


def predict_fraud_tool(tx_detail: dict[str, Any], include_explanation: bool = True) -> dict[str, Any]:
    service = get_prediction_service()
    if not service.is_loaded and not service.load():
        return {"available": False, "error": "ML model bundle is not trained/loaded."}
    try:
        res = service.predict_single(tx_detail, include_explanation=include_explanation)
        res["available"] = True
        return res
    except Exception as exc:
        logger.warning("predict_fraud_tool failed: %s", exc)
        return {"available": False, "error": str(exc)}


def get_anomaly_score_tool(db: Session, tx_detail: dict[str, Any]) -> dict[str, Any]:
    ref_id = tx_detail.get("id")
    if ref_id is not None:
        latest = (
            db.query(AnomalyResult)
            .filter(AnomalyResult.transaction_ref_id == ref_id)
            .order_by(AnomalyResult.evaluated_at.desc())
            .first()
        )
        if latest:
            return {
                "available": True,
                "detector_name": latest.detector_name,
                "raw_decision_score": latest.raw_decision_score,
                "normalized_anomaly_score": latest.normalized_anomaly_score,
                "is_anomaly": latest.is_anomaly,
                "classification": latest.classification,
                "contributing_signals": latest.contributing_signals or [],
            }
    pred = predict_fraud_tool(tx_detail, include_explanation=False)
    if pred.get("available") and pred.get("anomaly"):
        out = dict(pred["anomaly"])
        out["available"] = True
        return out
    return {"available": False, "error": "Anomaly detector output unavailable."}


def get_model_explanation_tool(db: Session, tx_detail: dict[str, Any]) -> dict[str, Any]:
    pred = predict_fraud_tool(tx_detail, include_explanation=True)
    if pred.get("available") and pred.get("explanation"):
        return {"available": True, **pred["explanation"]}
    ref_id = tx_detail.get("id")
    if ref_id is not None:
        rec = (
            db.query(ModelPrediction)
            .filter(ModelPrediction.transaction_ref_id == ref_id)
            .order_by(ModelPrediction.predicted_at.desc())
            .first()
        )
        if rec and rec.top_contributions:
            return {
                "available": True,
                "method": rec.explanation_method,
                "top_contributions": rec.top_contributions,
            }
    return {"available": False, "error": "Model explanation unavailable."}


def analyze_transaction_history(db: Session, tx_detail: dict[str, Any]) -> dict[str, Any]:
    """Examine origin account's prior transaction history, spending deviation, and velocity."""
    orig = tx_detail.get("origin_account_id")
    cur_step = int(tx_detail.get("step", 0))
    cur_amt = float(tx_detail.get("amount", 0.0))
    old_org = float(tx_detail.get("oldbalance_org", 0.0))
    new_org = float(tx_detail.get("newbalance_orig", 0.0))
    tx_type = str(tx_detail.get("tx_type", "")).upper()

    if not orig:
        return {"available": False, "behavioral_score": None, "error": "Origin account ID missing."}

    prior_rows = (
        db.query(Transaction)
        .filter(
            Transaction.origin_account_id == orig,
            Transaction.step <= cur_step,
            Transaction.transaction_id != tx_detail.get("transaction_id"),
        )
        .order_by(Transaction.step.desc())
        .limit(50)
        .all()
    )

    prior_amts = np.asarray([float(r.amount) for r in prior_rows], dtype=float)
    tx_count = int(len(prior_rows))
    avg_amt = float(prior_amts.mean()) if tx_count > 0 else 0.0
    max_amt = float(prior_amts.max()) if tx_count > 0 else 0.0
    std_amt = float(prior_amts.std(ddof=0)) if tx_count > 1 else 0.0

    # Trailing velocity counts
    vel_1h = sum(1 for r in prior_rows if cur_step - int(r.step) <= 1)
    vel_24h = sum(1 for r in prior_rows if cur_step - int(r.step) <= 24)
    time_since_prev = (cur_step - int(prior_rows[0].step)) if prior_rows else None

    drain_ratio = (cur_amt / (old_org + 1.0)) if old_org > 0 else 0.0
    expected_new = old_org + cur_amt if tx_type == "CASH_IN" else max(0.0, old_org - cur_amt)
    bal_error = abs(new_org - expected_new)
    ratio_to_avg = (cur_amt / (avg_amt + 1.0)) if avg_amt > 0 else 1.0

    # Transparent deterministic behavioral index [0, 1]
    score = 0.0
    flags: list[str] = []
    if tx_type in ("TRANSFER", "CASH_OUT") and drain_ratio >= 0.85:
        score += 0.35
        flags.append(f"High balance drain ratio ({drain_ratio * 100:.1f}% of available balance moved).")
    if ratio_to_avg >= 4.0 and tx_count >= 2:
        score += 0.25
        flags.append(f"Transaction amount is {ratio_to_avg:.1f}x above account's historical average (${avg_amt:,.2f}).")
    if vel_1h >= 2:
        score += 0.22
        flags.append(f"Burst velocity: {vel_1h} prior transaction(s) from this account within 1 hour.")
    elif vel_24h >= 4:
        score += 0.14
        flags.append(f"Elevated 24h velocity: {vel_24h} prior transactions.")
    if (cur_step % 24) <= 5 and tx_type in ("TRANSFER", "CASH_OUT"):
        score += 0.12
        flags.append(f"Off-hours activity (hour {cur_step % 24:02d}:00) for {tx_type}.")
    if bal_error >= 50.0:
        score += 0.15
        flags.append(f"Origin balance reconciliation discrepancy of ${bal_error:,.2f}.")
    if time_since_prev is not None and time_since_prev >= 168 and cur_amt >= 2500:
        score += 0.15
        flags.append(f"Dormant account reactivation ({time_since_prev} hours since prior activity).")

    recent_history = [
        {
            "transaction_id": r.transaction_id,
            "step": int(r.step),
            "timestamp": r.timestamp.isoformat() if r.timestamp else None,
            "tx_type": r.tx_type,
            "amount": float(r.amount),
            "dest": r.merchant_id or r.dest_account_id,
            "risk_level": r.latest_risk_level,
        }
        for r in prior_rows[:8]
    ]

    return {
        "available": True,
        "account_id": orig,
        "prior_tx_count": tx_count,
        "tx_count": tx_count,
        "avg_amount": round(avg_amt, 2),
        "max_amount": round(max_amt, 2),
        "std_amount": round(std_amt, 2),
        "amount_ratio_to_avg": round(ratio_to_avg, 2),
        "balance_drain_ratio": round(min(2.0, drain_ratio), 4),
        "balance_reconciliation_error": round(bal_error, 2),
        "velocity_1h": int(vel_1h),
        "velocity_24h": int(vel_24h),
        "time_since_prev_hours": time_since_prev,
        "behavioral_score": round(min(1.0, score), 4),
        "flags": flags,
        "recent_transactions": recent_history,
    }


def explore_transaction_graph(transaction_id: str, max_hops: int = 2) -> dict[str, Any]:
    engine = get_graph_engine()
    if not engine.is_built:
        return {
            "found": False,
            "graph_risk_score": None,
            "findings": ["Transaction relationship graph is not yet initialized."],
            "metrics": {},
            "shared_entities": {},
        }
    return engine.analyze_transaction_neighborhood(transaction_id, max_hops=max_hops)


def retrieve_investigation_policy(
    query: str,
    top_k: int = 4,
    category: str | None = None,
    risk_level: str | None = None,
) -> dict[str, Any]:
    rag = get_rag_pipeline()
    try:
        return rag.retrieve(query=query, top_k=top_k, category=category, risk_level=risk_level)
    except Exception as exc:
        logger.warning("RAG retrieval failed: %s", exc)
        return {
            "query": query,
            "backend_mode": "error",
            "has_relevant_context": False,
            "results": [],
            "note": f"Policy retrieval unavailable: {exc}",
        }


def compare_transactions_tool(db: Session, transaction_ids: list[str]) -> list[dict[str, Any]]:
    rows = (
        db.query(Transaction)
        .filter(Transaction.transaction_id.in_([t.strip().upper() for t in transaction_ids[:6]]))
        .all()
    )
    return [
        {
            "transaction_id": r.transaction_id,
            "tx_type": r.tx_type,
            "amount": float(r.amount),
            "origin_account_id": r.origin_account_id,
            "dest": r.merchant_id or r.dest_account_id,
            "latest_fraud_prob": r.latest_fraud_prob,
            "latest_anomaly_score": r.latest_anomaly_score,
            "latest_risk_score": r.latest_risk_score,
            "latest_risk_level": r.latest_risk_level,
            "investigation_status": r.investigation_status,
        }
        for r in rows
    ]


def list_recent_high_risk_investigations(db: Session, limit: int = 5) -> list[dict[str, Any]]:
    invs = db.query(Investigation).order_by(Investigation.created_at.desc()).limit(limit).all()
    return [
        {
            "investigation_id": inv.investigation_id,
            "risk_category": inv.risk_category,
            "composite_risk_score": inv.composite_risk_score,
            "status": inv.status,
            "summary": inv.summary[:220],
        }
        for inv in invs
    ]
