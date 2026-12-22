"""Model Performance Center, Comparison, Threshold Tuning & Drift Monitoring routes."""

from __future__ import annotations

import json
import math


def _sanitize_json(obj):
    if isinstance(obj, float):
        if math.isinf(obj):
            return 1.0 if obj > 0 else 0.0
        if math.isnan(obj):
            return 0.0
        return obj
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    return obj

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.database.session import get_db
from app.ml.predictor import get_prediction_service
from app.models.entities import EvaluationRun, ModelVersion
from app.schemas.api_schemas import ThresholdSimulateRequest

router = APIRouter(prefix="/api", tags=["models"])


def _load_eval_summary() -> dict:
    svc = get_prediction_service()
    if svc.eval_summary:
        return _sanitize_json(svc.eval_summary)
    settings = get_settings()
    summary_path = settings.resolve_path(settings.ml_artifacts_dir) / "evaluation_summary.json"
    if not summary_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Evaluation summary not found. Run `python scripts/train_models.py` first.",
        )
    data = _sanitize_json(json.loads(summary_path.read_text(encoding="utf-8")))
    svc.eval_summary = data
    return data


@router.get("/models/metrics")
def get_model_metrics(db: Session = Depends(get_db)):
    summary = _load_eval_summary()
    active_tag = summary.get("active_version_tag")
    models = summary.get("models", [])
    active_detail = next((m for m in models if m["version_tag"] == active_tag), models[0] if models else None)

    eval_history = []
    runs = (
        db.query(EvaluationRun)
        .join(ModelVersion)
        .order_by(EvaluationRun.evaluated_at.desc())
        .limit(20)
        .all()
    )
    for r in runs:
        eval_history.append(
            {
                "id": r.id,
                "version_tag": r.model_version.version_tag,
                "model_name": r.model_version.model_name,
                "is_active": r.model_version.is_active,
                "split_name": r.split_name,
                "precision": r.precision,
                "recall": r.recall,
                "f1_score": r.f1_score,
                "roc_auc": r.roc_auc,
                "pr_auc": r.pr_auc,
                "brier_score": r.brier_score,
                "threshold": r.threshold,
                "latency_ms": r.inference_latency_ms,
                "mlflow_run_id": r.mlflow_run_id,
                "evaluated_at": r.evaluated_at.isoformat(),
            }
        )

    return {
        "active_model": active_detail,
        "split_sizes": summary.get("split_sizes"),
        "train_fraud_rate": summary.get("train_fraud_rate"),
        "val_fraud_rate": summary.get("val_fraud_rate"),
        "test_fraud_rate": summary.get("test_fraud_rate"),
        "dataset_version": summary.get("dataset_version"),
        "trained_at": summary.get("trained_at"),
        "feature_provenance": summary.get("feature_provenance", {}),
        "evaluation_history": eval_history,
        "methodology_note": (
            "All metrics are calculated strictly on a held-out chronological test split. "
            "Decision thresholds and probability calibration are fitted exclusively on validation data."
        ),
    }


@router.get("/models/comparison")
def get_model_comparison():
    summary = _load_eval_summary()
    return {
        "active_version_tag": summary.get("active_version_tag"),
        "dataset_version": summary.get("dataset_version"),
        "split_sizes": summary.get("split_sizes"),
        "models": summary.get("models", []),
    }


@router.post("/models/threshold-simulate")
def simulate_threshold(payload: ThresholdSimulateRequest):
    svc = get_prediction_service()
    _load_eval_summary()
    try:
        return svc.simulate_threshold(payload.threshold)
    except RuntimeError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/monitoring/drift")
def get_drift_report():
    summary = _load_eval_summary()
    drift = summary.get("drift_report")
    if not drift:
        raise HTTPException(status_code=404, detail="Drift monitoring report not available.")
    return drift
