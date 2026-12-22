"""MLflow experiment tracking wrapper with graceful local fallback."""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger("finguard.mlflow")


def log_training_run(
    tracking_uri: str | None,
    run_name: str,
    params: dict[str, Any],
    metrics: dict[str, float],
    tags: dict[str, str] | None = None,
    experiment_name: str = "FinGuard-AI-Fraud-Detection",
) -> str | None:
    """Log parameters and evaluation metrics to MLflow when available."""
    if not tracking_uri:
        return None
    try:
        import mlflow

        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment_name)
        with mlflow.start_run(run_name=run_name) as run:
            mlflow.log_params({k: str(v)[:240] for k, v in params.items()})
            mlflow.log_metrics({k: float(v) for k, v in metrics.items() if v is not None})
            if tags:
                mlflow.set_tags(tags)
            return run.info.run_id
    except Exception as exc:
        logger.warning("MLflow logging skipped (%s).", exc)
        return None
