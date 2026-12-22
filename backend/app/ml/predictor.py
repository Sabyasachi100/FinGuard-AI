"""Singleton prediction service loading the trained FinGuard AI model bundle."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from app.core.config import get_settings
from app.ml.explainability import ModelExplainer
from app.ml.features import FEATURE_COLUMNS

logger = logging.getLogger("finguard.predictor")


class PredictionService:
    """Loads persisted ML + Anomaly + SHAP artifacts for real-time inference."""

    def __init__(self, artifacts_dir: Path | None = None) -> None:
        settings = get_settings()
        self.artifacts_dir = artifacts_dir or settings.resolve_path(settings.ml_artifacts_dir)
        self.bundle_path = self.artifacts_dir / "finguard_model_bundle.joblib"
        self.summary_path = self.artifacts_dir / "evaluation_summary.json"
        self.bundle: dict[str, Any] | None = None
        self.explainer: ModelExplainer | None = None
        self.eval_summary: dict[str, Any] | None = None

    @property
    def is_loaded(self) -> bool:
        return self.bundle is not None

    def load(self) -> bool:
        if not self.bundle_path.exists():
            logger.warning("Model bundle not found at %s. Run scripts/train_models.py first.", self.bundle_path)
            return False
        self.bundle = joblib.load(self.bundle_path)
        self.explainer = ModelExplainer(
            self.bundle["base_model"],
            self.bundle["feature_names"],
            self.bundle["background_sample"],
        )
        if self.summary_path.exists():
            self.eval_summary = json.loads(self.summary_path.read_text(encoding="utf-8"))
        logger.info("Loaded model bundle: %s (%s)", self.bundle["model_name"], self.bundle["version_tag"])
        return True

    def ensure_loaded(self) -> dict[str, Any]:
        if self.bundle is None and not self.load():
            raise RuntimeError(
                "Trained model bundle is not available. Run `python scripts/train_models.py` first."
            )
        assert self.bundle is not None
        return self.bundle

    def predict_single(self, tx_dict: dict[str, Any], include_explanation: bool = True) -> dict[str, Any]:
        bundle = self.ensure_loaded()
        settings = get_settings()
        t0 = time.perf_counter()

        row = {
            "step": int(tx_dict.get("step", 1)),
            "timestamp": tx_dict.get("timestamp") or "2026-10-15T12:00:00+00:00",
            "type": str(tx_dict.get("type", tx_dict.get("tx_type", "TRANSFER"))).upper(),
            "amount": float(tx_dict.get("amount", 0.0)),
            "nameOrig": str(tx_dict.get("nameOrig", tx_dict.get("origin_account_id", "C_UNKNOWN"))),
            "oldbalanceOrg": float(tx_dict.get("oldbalanceOrg", tx_dict.get("oldbalance_org", 0.0))),
            "newbalanceOrig": float(tx_dict.get("newbalanceOrig", tx_dict.get("newbalance_orig", 0.0))),
            "nameDest": str(tx_dict.get("nameDest", tx_dict.get("dest_account_id") or tx_dict.get("merchant_id") or "C_UNKNOWN")),
            "oldbalanceDest": float(tx_dict.get("oldbalanceDest", tx_dict.get("oldbalance_dest", 0.0))),
            "newbalanceDest": float(tx_dict.get("newbalanceDest", tx_dict.get("newbalance_dest", 0.0))),
        }
        df = pd.DataFrame([row])
        x_row = bundle["feature_engineer"].transform(df, causal_roll_forward=False, update_state=False)

        prob = float(bundle["calibrated_model"].predict_proba(x_row)[:, 1][0])
        threshold = float(bundle["decision_threshold"])
        pred_cls = int(prob >= threshold)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        anomaly = bundle["anomaly_detector"].score_dataframe(x_row)[0]

        explanation = None
        if include_explanation and self.explainer is not None:
            explanation = self.explainer.explain_local(x_row, top_k=8)

        # Preliminary risk tier from ML probability (full composite done by RiskScoringService)
        if prob >= settings.risk_threshold_high:
            risk_cat = "HIGH"
        elif prob >= settings.risk_threshold_medium:
            risk_cat = "MEDIUM"
        else:
            risk_cat = "LOW"

        return {
            "fraud_probability": round(prob, 5),
            "predicted_class": pred_cls,
            "decision_threshold": round(threshold, 4),
            "risk_category": risk_cat,
            "model_version": bundle["version_tag"],
            "model_name": bundle["model_name"],
            "is_calibrated": bool(bundle["is_calibrated"]),
            "latency_ms": round(latency_ms, 3),
            "extracted_features": {k: round(float(x_row.iloc[0][k]), 4) for k in FEATURE_COLUMNS},
            "anomaly": anomaly,
            "explanation": explanation,
        }

    def predict_batch(self, df: pd.DataFrame, causal_roll_forward: bool = True) -> dict[str, Any]:
        bundle = self.ensure_loaded()
        settings = get_settings()
        t0 = time.perf_counter()

        x_mat = bundle["feature_engineer"].transform(
            df,
            causal_roll_forward=causal_roll_forward,
            update_state=False,
        )
        probs = bundle["calibrated_model"].predict_proba(x_mat)[:, 1]
        threshold = float(bundle["decision_threshold"])
        anomalies = bundle["anomaly_detector"].score_dataframe(x_mat)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        items = []
        for i in range(len(df)):
            p = float(probs[i])
            if p >= settings.risk_threshold_high:
                rc = "HIGH"
            elif p >= settings.risk_threshold_medium:
                rc = "MEDIUM"
            else:
                rc = "LOW"
            items.append(
                {
                    "index": i,
                    "fraud_probability": round(p, 5),
                    "predicted_class": int(p >= threshold),
                    "risk_category": rc,
                    "anomaly": anomalies[i],
                    "extracted_features": {k: round(float(x_mat.iloc[i][k]), 4) for k in FEATURE_COLUMNS},
                }
            )
        return {
            "model_version": bundle["version_tag"],
            "model_name": bundle["model_name"],
            "decision_threshold": round(threshold, 4),
            "count": len(items),
            "total_latency_ms": round(elapsed_ms, 2),
            "avg_latency_ms": round(elapsed_ms / max(1, len(items)), 4),
            "predictions": items,
        }

    def simulate_threshold(self, threshold: float) -> dict[str, Any]:
        if not self.eval_summary or "held_out_eval" not in self.eval_summary:
            raise RuntimeError("No held-out evaluation predictions available.")
        y_true = np.asarray(self.eval_summary["held_out_eval"]["y_true"], dtype=int)
        probs = np.asarray(self.eval_summary["held_out_eval"]["probabilities"], dtype=float)
        preds = (probs >= threshold).astype(int)

        tp = int(((preds == 1) & (y_true == 1)).sum())
        fp = int(((preds == 1) & (y_true == 0)).sum())
        tn = int(((preds == 0) & (y_true == 0)).sum())
        fn = int(((preds == 0) & (y_true == 1)).sum())
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        fpr = fp / max(1, fp + tn)
        fnr = fn / max(1, fn + tp)

        return {
            "threshold": round(float(threshold), 3),
            "precision": round(float(prec), 4),
            "recall": round(float(rec), 4),
            "f1_score": round(float(f1), 4),
            "false_positive_rate": round(float(fpr), 4),
            "false_negative_rate": round(float(fnr), 4),
            "flagged_count": int(tp + fp),
            "sample_count": int(len(y_true)),
            "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        }


_service_singleton: PredictionService | None = None


def get_prediction_service() -> PredictionService:
    global _service_singleton
    if _service_singleton is None:
        _service_singleton = PredictionService()
    return _service_singleton
