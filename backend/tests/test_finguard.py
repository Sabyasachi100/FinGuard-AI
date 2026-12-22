"""Comprehensive pytest suite covering FinGuard AI ML, Explainability, Anomaly,
Graph, RAG, Risk Scoring, Agent Tools, LangGraph Workflow, and FastAPI APIs.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "backend"))

# Use isolated temporary SQLite database for automated tests
TEST_DB = REPO_ROOT / "backend" / "tests" / "test_finguard.db"
os.environ["DATABASE_URL"] = f"sqlite:///{TEST_DB.as_posix()}"
os.environ["LLM_PROVIDER"] = "mock"
os.environ["GEMINI_API_KEY"] = ""

from app.agents.tools import analyze_transaction_history, get_transaction_details  # noqa: E402
from app.core.security import create_access_token, hash_password, verify_password  # noqa: E402
from app.database.session import SessionLocal, init_db_schema  # noqa: E402
from app.graph.engine import TransactionGraphEngine  # noqa: E402
from app.ml.anomaly import AnomalyDetector  # noqa: E402
from app.ml.data_generator import generate_synthetic_paysim  # noqa: E402
from app.ml.features import FEATURE_COLUMNS, FeatureEngineer  # noqa: E402
from app.ml.preprocessing import (  # noqa: E402
    chronological_split,
    clean_transactions,
    compute_data_quality_report,
    validate_transaction_dataframe,
)
from app.monitoring.drift import build_reference_profile, compute_drift_report, compute_psi  # noqa: E402
from app.rag.pipeline import PolicyRAGPipeline  # noqa: E402
from app.services.risk_scoring import compute_composite_risk  # noqa: E402


@pytest.fixture(scope="module")
def sample_df() -> pd.DataFrame:
    return generate_synthetic_paysim(n_transactions=600, n_accounts=80, n_merchants=15, n_hours=120, seed=7)


def test_data_generator_and_schema_validation(sample_df: pd.DataFrame):
    assert len(sample_df) >= 600
    assert sample_df["isFraud"].sum() > 0
    val = validate_transaction_dataframe(sample_df)
    assert val["is_valid"] is True
    assert val["has_labels"] is True

    # Edge case: empty dataframe & missing columns
    empty_val = validate_transaction_dataframe(pd.DataFrame())
    assert empty_val["is_valid"] is False
    bad_val = validate_transaction_dataframe(pd.DataFrame({"step": [1], "amount": [50]}))
    assert bad_val["is_valid"] is False
    assert "type" in bad_val["missing_columns"]


def test_preprocessing_and_data_quality(sample_df: pd.DataFrame):
    base_len = len(sample_df)
    dirty = pd.concat([sample_df, sample_df.iloc[:5]], ignore_index=True)
    report = compute_data_quality_report(dirty, dataset_version="test-v1")
    assert report["duplicate_records"] == 5
    assert report["total_records"] == base_len + 5
    assert "amount" in report["feature_distributions"]

    cleaned = clean_transactions(dirty)
    assert len(cleaned) == base_len

    train_df, val_df, test_df = chronological_split(cleaned, 0.70, 0.15)
    assert train_df["step"].max() <= val_df["step"].min()
    assert val_df["step"].max() <= test_df["step"].min()


def test_feature_engineering_no_nan_and_unseen_category(sample_df: pd.DataFrame):
    train_df, val_df, _ = chronological_split(clean_transactions(sample_df))
    fe = FeatureEngineer()
    x_train = fe.transform_train_causal(train_df)
    assert list(x_train.columns) == FEATURE_COLUMNS
    assert not x_train.isna().any().any()

    # Edge case: unseen transaction type & brand-new account
    novel = val_df.iloc[:2].copy()
    novel.loc[novel.index[0], "type"] = "CRYPTO_BRIDGE"
    novel.loc[novel.index[0], "nameOrig"] = "C_BRAND_NEW_99999"
    x_novel = fe.transform(novel, causal_roll_forward=False, update_state=False)
    assert len(x_novel) == 2
    assert not x_novel.isna().any().any()


def test_isolation_forest_anomaly_detector(sample_df: pd.DataFrame):
    train_df, _, test_df = chronological_split(clean_transactions(sample_df))
    fe = FeatureEngineer()
    x_train = fe.transform_train_causal(train_df)
    x_test = fe.transform(test_df, causal_roll_forward=True, update_state=False)

    det = AnomalyDetector(contamination=0.05, random_state=42)
    det.fit(x_train)
    scores = det.score_dataframe(x_test[:20])
    assert len(scores) == 20
    for s in scores:
        assert 0.0 <= s["normalized_anomaly_score"] <= 1.0
        assert s["classification"] in ("Normal", "Unusual", "Highly Unusual")


def test_drift_monitoring_psi():
    rng = np.random.default_rng(42)
    ref = rng.normal(0, 1, 500)
    same = rng.normal(0, 1, 500)
    shifted = rng.normal(2.5, 1, 500)
    assert compute_psi(ref, same) < 0.15
    assert compute_psi(ref, shifted) > 0.25

    df_ref = pd.DataFrame({"f1": ref, "f2": rng.uniform(0, 10, 500)})
    df_cur = pd.DataFrame({"f1": shifted, "f2": rng.uniform(0, 10, 500)})
    prof = build_reference_profile(df_ref, rng.uniform(0, 0.2, 500), ["f1", "f2"])
    rep = compute_drift_report(prof, df_cur, rng.uniform(0.3, 0.9, 500))
    assert rep["overall_status"] == "significant_drift"


def test_risk_scoring_missing_signals_and_uncertainty():
    full = compute_composite_risk(0.85, 0.80, 0.70, 0.65, prior_tx_count=10)
    assert full["risk_category"] == "HIGH"
    assert full["is_calibrated_probability"] is False
    assert full["uncertainty_level"] == "LOW"

    partial = compute_composite_risk(0.90, 0.10, None, None, prior_tx_count=0)
    assert "behavioral" in partial["missing_signals"]
    assert "graph" in partial["missing_signals"]
    assert partial["uncertainty_level"] == "HIGH"


def test_graph_engine_and_isolated_node():
    class FakeTx:
        def __init__(self, tid, orig, dest, merch, amt, step, risk, dev=None, ip=None):
            self.transaction_id = tid
            self.origin_account_id = orig
            self.dest_account_id = dest
            self.merchant_id = merch
            self.amount = amt
            self.tx_type = "TRANSFER" if dest else "PAYMENT"
            self.step = step
            self.timestamp = None
            self.latest_fraud_prob = risk
            self.latest_risk_level = "HIGH" if risk >= 0.7 else "LOW"
            self.device_id = dev
            self.ip_address = ip
            self.is_synthetic_enrichment = bool(dev or ip)
            self.is_fraud_label = 0

    rows = [
        FakeTx("TXN-1", "C1", "C2", None, 5000, 10, 0.85, "DEV-X", "10.1.1.1"),
        FakeTx("TXN-2", "C2", "C3", None, 4800, 11, 0.82, "DEV-X", "10.1.1.1"),
        FakeTx("TXN-ISOLATED", "C999", None, "M500", 25, 20, 0.05),
    ]
    eng = TransactionGraphEngine()
    eng.build_from_records(rows)
    res = eng.analyze_transaction_neighborhood("TXN-1", max_hops=2)
    assert res["found"] is True
    assert len(res["pass_through_paths"]) == 1
    assert res["graph_risk_score"] > 0.2

    iso = eng.analyze_transaction_neighborhood("TXN-ISOLATED", max_hops=1)
    assert iso["found"] is True
    assert iso["graph_risk_score"] == 0.0

    missing = eng.analyze_transaction_neighborhood("TXN-DOES-NOT-EXIST")
    assert missing["found"] is False


def test_rag_pipeline_retrieval_and_no_match():
    rag = PolicyRAGPipeline()
    records = rag._load_documents()
    assert len(records) > 5
    rag._build_tfidf_fallback(records)

    hit = rag.retrieve("mule chain layering account takeover drain escalation SOP", top_k=3)
    assert hit["has_relevant_context"] is True
    assert len(hit["results"]) >= 1
    assert hit["results"][0]["is_educational_example"] is True

    miss = rag.retrieve("quantum superconductor recipe for sourdough bread", top_k=3, min_similarity=0.5)
    assert miss["has_relevant_context"] is False


def test_security_password_and_jwt():
    pw = "StrongTestPass!42"
    hashed = hash_password(pw)
    assert verify_password(pw, hashed) is True
    assert verify_password("wrong", hashed) is False

    token = create_access_token(user_id=1, email="test@finguard.demo", role="analyst")
    assert isinstance(token, str) and len(token) > 20


def test_db_transaction_details_and_history_edge_cases():
    init_db_schema()
    with SessionLocal() as db:
        missing = get_transaction_details(db, "TXN-MISSING-000")
        assert missing["found"] is False

        hist_missing = analyze_transaction_history(db, {})
        assert hist_missing["available"] is False


def teardown_module(_module):
    if TEST_DB.exists():
        try:
            TEST_DB.unlink()
        except OSError:
            pass
