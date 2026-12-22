"""Dedicated unit & integration tests for the complete FinGuard AI ML Engine."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "backend"))

from app.ml.anomaly import AnomalyDetector  # noqa: E402
from app.ml.data_generator import generate_synthetic_paysim  # noqa: E402
from app.ml.explainability import ModelExplainer  # noqa: E402
from app.ml.features import FEATURE_COLUMNS, FeatureEngineer  # noqa: E402
from app.ml.predictor import PredictionService  # noqa: E402
from app.ml.preprocessing import chronological_split, clean_transactions, validate_transaction_dataframe  # noqa: E402
from app.ml.trainer import train_pipeline, tune_threshold_on_validation  # noqa: E402


@pytest.fixture(scope="module")
def ml_sample_df() -> pd.DataFrame:
    return generate_synthetic_paysim(
        n_transactions=900,
        n_accounts=90,
        n_merchants=18,
        n_hours=180,
        seed=99,
    )


def test_paysim_schema_edge_cases(ml_sample_df: pd.DataFrame):
    ok = validate_transaction_dataframe(ml_sample_df)
    assert ok["is_valid"] is True
    assert ok["has_labels"] is True

    # Negative amount + unknown type produce warnings, unlabeled disables supervised eval
    unlabeled = ml_sample_df.drop(columns=["isFraud"]).copy()
    unlabeled.loc[0, "amount"] = -10.0
    unlabeled.loc[0, "type"] = "WIRE_UNKNOWN"
    res = validate_transaction_dataframe(unlabeled)
    assert res["is_valid"] is True
    assert res["has_labels"] is False
    assert any("negative" in w.lower() for w in res["warnings"])
    assert any("unseen" in w.lower() for w in res["warnings"])


def test_feature_engineering_no_future_leakage(ml_sample_df: pd.DataFrame):
    cleaned = clean_transactions(ml_sample_df)
    train_df, val_df, test_df = chronological_split(cleaned, 0.70, 0.15)
    assert train_df["step"].max() <= val_df["step"].min()
    assert val_df["step"].max() <= test_df["step"].min()

    fe = FeatureEngineer()
    x_train = fe.transform_train_causal(train_df)
    # Capture fitted state snapshot before transforming validation/test
    before_count = sum(v["count"] for v in fe.account_stats.values())
    _ = fe.transform(val_df, causal_roll_forward=True, update_state=False)
    after_count = sum(v["count"] for v in fe.account_stats.values())
    assert before_count == after_count, "Val/test transform must never mutate training baseline state."

    # First transaction of an account in training must see 0 prior count
    first_orig = train_df.iloc[0]["nameOrig"]
    first_idx = train_df.index[train_df["nameOrig"] == first_orig][0]
    assert x_train.loc[first_idx, "acct_tx_count_prior"] == 0.0


def test_threshold_selection_returns_f1_and_high_recall():
    rng = np.random.default_rng(7)
    y_val = np.array([0] * 180 + [1] * 20)
    probs = np.concatenate([rng.uniform(0.0, 0.45, 180), rng.uniform(0.35, 0.99, 20)])
    best_t, sweep, hr = tune_threshold_on_validation(y_val, probs, min_recall_target=0.85)
    assert 0.05 <= best_t <= 0.95
    assert len(sweep) == 37
    assert hr is not None
    assert hr["recall"] >= 0.85


def test_full_training_pipeline_tuning_calibration_artifacts_and_reports(
    ml_sample_df: pd.DataFrame,
    tmp_path: Path,
):
    artifacts_dir = tmp_path / "artifacts"
    eval_dir = tmp_path / "evaluation"

    summary = train_pipeline(
        raw_df=ml_sample_df,
        artifacts_dir=artifacts_dir,
        dataset_version="pytest-synthetic-v1",
        mlflow_tracking_uri=None,
        evaluation_dir=eval_dir,
        enable_tuning=True,
        seed=42,
    )

    # All 3 candidate models evaluated and saved individually
    assert len(summary["models"]) == 3
    algos = {m["key"] for m in summary["models"]}
    assert algos == {"logistic_regression", "random_forest", "xgboost"}

    for m in summary["models"]:
        assert Path(m["artifact_path"]).exists()
        assert m["tuning_summary"]["cv_splits"] == 3
        assert m["tuning_summary"]["n_candidates_evaluated"] >= 4
        assert "none" in m["calibration_comparison"]
        mt = m["metrics"]
        assert 0.0 <= mt["pr_auc"] <= 1.0
        assert 0.0 <= mt["roc_auc"] <= 1.0
        assert mt["log_loss"] >= 0.0
        assert mt["brier_score"] >= 0.0
        assert len(m["explainability"]["feature_importance"]) > 0

    # Strict JSON compliance (no NaN / Infinity)
    eval_json_raw = (artifacts_dir / "evaluation_summary.json").read_text(encoding="utf-8")
    json.loads(eval_json_raw)  # raises if invalid JSON

    # All standalone artifacts exist
    assert (artifacts_dir / "preprocessing_pipeline.joblib").exists()
    assert (artifacts_dir / "isolation_forest.joblib").exists()
    assert (artifacts_dir / "finguard_model_bundle.joblib").exists()
    assert (eval_dir / "model_comparison_report.md").exists()
    assert (eval_dir / "model_comparison_report.json").exists()

    report_md = (eval_dir / "model_comparison_report.md").read_text(encoding="utf-8")
    assert "Model Comparison Report" in report_md
    assert "Logistic Regression" in report_md
    assert "Random Forest" in report_md
    assert "XGBoost" in report_md or "HistGradientBoosting" in report_md
    assert "Isolation Forest" in report_md

    # Verify saved preprocessing pipeline and anomaly detector reload cleanly
    preproc = joblib.load(artifacts_dir / "preprocessing_pipeline.joblib")
    assert preproc["feature_columns"] == FEATURE_COLUMNS
    iso = joblib.load(artifacts_dir / "isolation_forest.joblib")
    assert isinstance(iso, AnomalyDetector) and iso.is_fitted is True

    # Verify PredictionService end-to-end inference, SHAP local attribution, and threshold sim
    svc = PredictionService(artifacts_dir=artifacts_dir)
    assert svc.load() is True
    pred = svc.predict_single(
        {
            "step": 150,
            "type": "TRANSFER",
            "amount": 18000.0,
            "nameOrig": "C_TEST_NEW",
            "oldbalanceOrg": 18500.0,
            "newbalanceOrig": 500.0,
            "nameDest": "C_DEST_NEW",
            "oldbalanceDest": 0.0,
            "newbalanceDest": 18000.0,
        },
        include_explanation=True,
    )
    assert 0.0 <= pred["fraud_probability"] <= 1.0
    assert pred["risk_category"] in ("LOW", "MEDIUM", "HIGH")
    assert len(pred["explanation"]["top_contributions"]) > 0
    assert 0.0 <= pred["anomaly"]["normalized_anomaly_score"] <= 1.0

    sim = svc.simulate_threshold(0.35)
    assert sim["threshold"] == 0.35
    assert sim["sample_count"] == summary["split_sizes"]["test"]
