"""Health and Executive Overview Dashboard API routes (100% live DB metrics)."""

from __future__ import annotations

from datetime import datetime
from typing import Optional

from fastapi import APIRouter, Depends, Query
from sqlalchemy import Date, cast, func, text
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.database.session import get_db
from app.graph.engine import get_graph_engine
from app.ml.predictor import get_prediction_service
from app.models.entities import EvaluationRun, Investigation, ModelVersion, Transaction
from app.rag.pipeline import get_rag_pipeline

router = APIRouter(prefix="/api", tags=["dashboard"])


@router.get("/health")
def health_check(db: Session = Depends(get_db)):
    settings = get_settings()
    db_ok = False
    db_dialect = "unknown"
    try:
        db.execute(text("SELECT 1"))
        db_ok = True
        db_dialect = db.get_bind().dialect.name
    except Exception:
        db_ok = False

    pred_svc = get_prediction_service()
    graph_eng = get_graph_engine()
    rag = get_rag_pipeline()
    tx_count = db.query(func.count(Transaction.id)).scalar() if db_ok else 0

    return {
        "status": "healthy" if db_ok else "degraded",
        "app": settings.app_name,
        "version": settings.app_version,
        "database": {"connected": db_ok, "dialect": db_dialect, "transactions": int(tx_count or 0)},
        "ml_model": {
            "loaded": pred_svc.is_loaded,
            "version": pred_svc.bundle["version_tag"] if pred_svc.is_loaded else None,
            "model_name": pred_svc.bundle["model_name"] if pred_svc.is_loaded else None,
        },
        "graph_engine": {
            "built": graph_eng.is_built,
            "nodes": graph_eng.node_count,
            "edges": graph_eng.edge_count,
        },
        "rag_engine": {"backend_mode": rag.backend_mode},
        "llm_mode": settings.active_llm_mode,
        "is_live_llm": settings.is_live_llm,
        "disclaimer": "Independent educational/research prototype. Not affiliated with PayPal.",
    }


@router.get("/dashboard/summary")
def dashboard_summary(
    start_date: Optional[str] = Query(default=None),
    end_date: Optional[str] = Query(default=None),
    risk_level: Optional[str] = Query(default=None),
    tx_type: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
):
    q = db.query(Transaction)
    if start_date:
        try:
            dt = datetime.fromisoformat(start_date.replace("Z", "+00:00"))
            q = q.filter(Transaction.timestamp >= dt)
        except ValueError:
            pass
    if end_date:
        try:
            dt = datetime.fromisoformat(end_date.replace("Z", "+00:00"))
            q = q.filter(Transaction.timestamp <= dt)
        except ValueError:
            pass
    if risk_level and risk_level.upper() in ("LOW", "MEDIUM", "HIGH"):
        q = q.filter(Transaction.latest_risk_level == risk_level.upper())
    if tx_type and tx_type.upper() != "ALL":
        q = q.filter(Transaction.tx_type == tx_type.upper())

    total_tx = int(q.count())
    total_volume = float(q.with_entities(func.coalesce(func.sum(Transaction.amount), 0.0)).scalar() or 0.0)
    flagged_tx = int(
        q.filter(Transaction.latest_risk_level.in_(["MEDIUM", "HIGH"])).count()
    )
    high_risk_tx = int(q.filter(Transaction.latest_risk_level == "HIGH").count())

    has_labels = int(q.filter(Transaction.is_fraud_label.isnot(None)).count()) > 0
    confirmed_fraud = (
        int(q.filter(Transaction.is_fraud_label == 1).count()) if has_labels else None
    )
    detected_true_fraud = (
        int(
            q.filter(
                Transaction.is_fraud_label == 1,
                Transaction.latest_risk_level.in_(["MEDIUM", "HIGH"]),
            ).count()
        )
        if has_labels
        else None
    )
    detection_rate = (
        round(detected_true_fraud / confirmed_fraud, 4)
        if (confirmed_fraud and confirmed_fraud > 0 and detected_true_fraud is not None)
        else None
    )

    # Active investigation queue counts
    inv_counts_raw = (
        db.query(Investigation.status, func.count(Investigation.id))
        .group_by(Investigation.status)
        .all()
    )
    inv_status_counts = {str(s): int(c) for s, c in inv_counts_raw}
    open_queue = sum(
        inv_status_counts.get(k, 0) for k in ("Pending", "Under Review", "Escalated")
    )

    # Risk distribution
    risk_rows = (
        q.with_entities(Transaction.latest_risk_level, func.count(Transaction.id))
        .group_by(Transaction.latest_risk_level)
        .all()
    )
    risk_map = {str(k): int(v) for k, v in risk_rows}
    risk_distribution = [
        {"name": "Low Risk", "level": "LOW", "count": risk_map.get("LOW", 0)},
        {"name": "Medium Risk", "level": "MEDIUM", "count": risk_map.get("MEDIUM", 0)},
        {"name": "High Risk", "level": "HIGH", "count": risk_map.get("HIGH", 0)},
    ]

    # Daily volume & flagged trend (computed in Python to stay dialect-agnostic PG + SQLite)
    trend_rows = q.with_entities(
        Transaction.timestamp,
        Transaction.amount,
        Transaction.latest_risk_level,
        Transaction.is_fraud_label,
    ).all()
    daily: dict[str, dict] = {}
    for ts, amt, r_lvl, lbl in trend_rows:
        day_key = ts.strftime("%Y-%m-%d") if ts else "unknown"
        bucket = daily.setdefault(
            day_key,
            {"date": day_key, "total": 0, "flagged": 0, "high_risk": 0, "fraud_labels": 0, "volume": 0.0},
        )
        bucket["total"] += 1
        bucket["volume"] += float(amt or 0.0)
        if r_lvl in ("MEDIUM", "HIGH"):
            bucket["flagged"] += 1
        if r_lvl == "HIGH":
            bucket["high_risk"] += 1
        if lbl == 1:
            bucket["fraud_labels"] += 1
    volume_trends = [
        {**v, "volume": round(v["volume"], 2)}
        for _, v in sorted(daily.items(), key=lambda kv: kv[0])
    ]

    # Active model metrics from held-out EvaluationRun
    active_model = db.query(ModelVersion).filter(ModelVersion.is_active.is_(True)).first()
    active_eval = None
    if active_model:
        active_eval = (
            db.query(EvaluationRun)
            .filter(EvaluationRun.model_version_id == active_model.id)
            .order_by(EvaluationRun.evaluated_at.desc())
            .first()
        )

    # Fallback to evaluation_summary.json if DB has no model row yet
    pred_svc = get_prediction_service()
    model_health = {
        "loaded": pred_svc.is_loaded,
        "model_name": active_model.model_name if active_model else (pred_svc.bundle["model_name"] if pred_svc.is_loaded else None),
        "version_tag": active_model.version_tag if active_model else (pred_svc.bundle["version_tag"] if pred_svc.is_loaded else None),
        "is_calibrated": bool(active_model.is_calibrated) if active_model else False,
        "decision_threshold": float(active_model.decision_threshold) if active_model else None,
        "precision": round(float(active_eval.precision), 4) if active_eval else None,
        "recall": round(float(active_eval.recall), 4) if active_eval else None,
        "f1_score": round(float(active_eval.f1_score), 4) if active_eval else None,
        "roc_auc": round(float(active_eval.roc_auc), 4) if active_eval else None,
        "pr_auc": round(float(active_eval.pr_auc), 4) if active_eval else None,
        "false_positive_rate": round(float(active_eval.false_positive_rate), 4) if active_eval else None,
        "inference_latency_ms": round(float(active_eval.inference_latency_ms), 4) if active_eval else None,
        "evaluated_at": active_eval.evaluated_at.isoformat() if active_eval else None,
    }
    drift_status = (pred_svc.eval_summary or {}).get("drift_report", {}).get("overall_status", "unknown")
    model_health["drift_status"] = drift_status

    # Recent suspicious transactions
    recent_susp = (
        q.filter(Transaction.latest_risk_level.in_(["HIGH", "MEDIUM"]))
        .order_by(Transaction.timestamp.desc(), Transaction.latest_risk_score.desc().nullslast())
        .limit(10)
        .all()
    )
    recent_items = [
        {
            "transaction_id": r.transaction_id,
            "timestamp": r.timestamp.isoformat() if r.timestamp else None,
            "origin_account_id": r.origin_account_id,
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
        }
        for r in recent_susp
    ]

    settings = get_settings()
    return {
        "kpis": {
            "total_transactions": total_tx,
            "total_volume": round(total_volume, 2),
            "flagged_transactions": flagged_tx,
            "high_risk_transactions": high_risk_tx,
            "confirmed_fraud_cases": confirmed_fraud,
            "labels_available": has_labels,
            "investigation_queue": open_queue,
            "investigation_status_counts": inv_status_counts,
            "fraud_detection_rate": detection_rate,
            "model_precision": model_health["precision"],
            "model_recall": model_health["recall"],
        },
        "risk_distribution": risk_distribution,
        "volume_trends": volume_trends,
        "model_health": model_health,
        "recent_suspicious": recent_items,
        "llm_mode": settings.active_llm_mode,
        "dataset_note": "Synthetic PaySim-compatible demonstration data. Not real PayPal transactions.",
    }
