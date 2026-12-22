"""Seed PostgreSQL / SQLAlchemy DB with demo users, accounts, merchants, scored transactions,
model versions, held-out evaluation runs, and initial LangGraph investigations.
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "backend"))

from app.agents.workflow import run_and_persist_investigation  # noqa: E402
from app.core.config import get_settings  # noqa: E402
from app.core.logging_config import configure_logging  # noqa: E402
from app.core.security import hash_password  # noqa: E402
from app.database.session import SessionLocal, init_db_schema  # noqa: E402
from app.graph.engine import get_graph_engine  # noqa: E402
from app.ml.predictor import get_prediction_service  # noqa: E402
from app.ml.preprocessing import chronological_split, clean_transactions  # noqa: E402
from app.models.entities import (  # noqa: E402
    Account,
    AnomalyResult,
    EvaluationRun,
    Investigation,
    Merchant,
    ModelPrediction,
    ModelVersion,
    Transaction,
    User,
)
from app.services.audit import write_audit_log  # noqa: E402


def seed_all(max_rows: int = 3500) -> None:
    configure_logging()
    settings = get_settings()
    init_db_schema()

    pred_svc = get_prediction_service()
    if not pred_svc.load():
        raise RuntimeError("Model bundle missing! Run scripts/train_models.py first.")

    sample_csv = REPO_ROOT / "data" / "sample" / "synthetic_paysim_sample.csv"
    if not sample_csv.exists():
        raise RuntimeError(f"Dataset missing at {sample_csv}. Run scripts/generate_synthetic_data.py first.")

    df = clean_transactions(pd.read_csv(sample_csv))
    # Preserve chronological split labels matching trainer
    train_df, val_df, test_df = chronological_split(df, 0.70, 0.15)
    full_df = pd.concat([train_df, val_df, test_df], ignore_index=True)

    # Seed latest `max_rows` (keeping all test + val + tail of train) for snappy dashboard queries
    seed_df = full_df.tail(max_rows).reset_index(drop=True)

    print(f"Scoring {len(seed_df)} transactions with {pred_svc.bundle['model_name']}...")
    batch_res = pred_svc.predict_batch(seed_df, causal_roll_forward=True)
    preds = batch_res["predictions"]

    summary_path = settings.resolve_path(settings.ml_artifacts_dir) / "evaluation_summary.json"
    eval_summary = json.loads(summary_path.read_text(encoding="utf-8"))

    with SessionLocal() as db:
        # 1. Seed demo users
        demo_users = [
            ("analyst@finguard.demo", "Elena Park (Demo Analyst)", "analyst", "FinGuardDemo123!"),
            ("admin@finguard.demo", "Marcus Chen (Demo Lead)", "admin", "FinGuardAdmin123!"),
            ("viewer@finguard.demo", "Priya Nair (Demo Viewer)", "viewer", "FinGuardView123!"),
        ]
        for email, full_name, role, pw in demo_users:
            if not db.query(User).filter(User.email == email).first():
                db.add(User(email=email, full_name=full_name, role=role, hashed_password=hash_password(pw)))
        db.commit()

        # 2. Sync model versions & held-out evaluation runs (mark previous versions inactive!)
        db.query(ModelVersion).update({ModelVersion.is_active: False})
        active_mv = None
        for m in eval_summary["models"]:
            existing_mv = db.query(ModelVersion).filter(ModelVersion.version_tag == m["version_tag"]).first()
            is_act = m["version_tag"] == eval_summary["active_version_tag"]
            if existing_mv:
                existing_mv.is_active = is_act
                existing_mv.decision_threshold = float(m["decision_threshold"])
                existing_mv.is_calibrated = bool(m["is_calibrated"])
                existing_mv.calibration_method = m["calibration_method"]
            else:
                existing_mv = ModelVersion(
                    version_tag=m["version_tag"],
                    model_name=m["model_name"],
                    algorithm=m["algorithm"],
                    is_active=is_act,
                    is_calibrated=bool(m["is_calibrated"]),
                    calibration_method=m["calibration_method"],
                    decision_threshold=float(m["decision_threshold"]),
                    dataset_version=eval_summary["dataset_version"],
                    feature_names=pred_svc.bundle["feature_names"],
                    hyperparameters=m["hyperparameters"],
                    artifact_path=eval_summary["bundle_path"],
                    mlflow_run_id=m.get("mlflow_run_id"),
                )
                db.add(existing_mv)
                db.flush()
                mt = m["metrics"]
                db.add(
                    EvaluationRun(
                        model_version_id=existing_mv.id,
                        split_name="test",
                        sample_count=int(mt["sample_count"]),
                        positive_count=int(mt["positive_count"]),
                        threshold=float(mt["threshold"]),
                        precision=float(mt["precision"]),
                        recall=float(mt["recall"]),
                        f1_score=float(mt["f1_score"]),
                        roc_auc=float(mt["roc_auc"]),
                        pr_auc=float(mt["pr_auc"]),
                        brier_score=float(mt["brier_score"]),
                        false_positive_rate=float(mt["false_positive_rate"]),
                        false_negative_rate=float(mt["false_negative_rate"]),
                        inference_latency_ms=float(mt["inference_latency_ms"]),
                        confusion_matrix=mt["confusion_matrix"],
                        roc_curve=mt["roc_curve"],
                        pr_curve=mt["pr_curve"],
                        feature_importance=(m.get("explainability") or {}).get("feature_importance"),
                        mlflow_run_id=m.get("mlflow_run_id"),
                    )
                )
            if is_act:
                active_mv = existing_mv
        db.commit()

        # 3. Skip tx seeding if already populated
        existing_tx_cnt = db.query(Transaction).count()
        if existing_tx_cnt == 0:
            print("Inserting accounts, merchants, transactions, predictions, and anomaly results...")
            acct_cache: dict[str, dict] = {}
            merch_cache: dict[str, dict] = {}
            for _, row in seed_df.iterrows():
                orig = str(row["nameOrig"])
                dest = str(row["nameDest"])
                amt = float(row["amount"])
                ts = datetime.fromisoformat(str(row["timestamp"]).replace("Z", "+00:00"))

                a_entry = acct_cache.setdefault(
                    orig,
                    {"type": "CUSTOMER", "loc": row.get("location"), "sent_cnt": 0, "recv_cnt": 0, "sent_amt": 0.0, "first": ts, "last": ts},
                )
                a_entry["sent_cnt"] += 1
                a_entry["sent_amt"] += amt
                a_entry["first"] = min(a_entry["first"], ts)
                a_entry["last"] = max(a_entry["last"], ts)

                if dest.startswith("M"):
                    m_entry = merch_cache.setdefault(
                        dest,
                        {"cat": row.get("merchant_category") or "GENERAL_RETAIL", "loc": row.get("location"), "cnt": 0, "vol": 0.0},
                    )
                    m_entry["cnt"] += 1
                    m_entry["vol"] += amt
                else:
                    d_entry = acct_cache.setdefault(
                        dest,
                        {"type": "CUSTOMER", "loc": row.get("location"), "sent_cnt": 0, "recv_cnt": 0, "sent_amt": 0.0, "first": ts, "last": ts},
                    )
                    d_entry["recv_cnt"] += 1

            for aid, info in acct_cache.items():
                db.add(
                    Account(
                        account_id=aid,
                        account_type=info["type"],
                        home_location=str(info["loc"]) if pd.notna(info["loc"]) else None,
                        total_sent_count=info["sent_cnt"],
                        total_received_count=info["recv_cnt"],
                        total_sent_amount=round(info["sent_amt"], 2),
                        avg_tx_amount=round(info["sent_amt"] / max(1, info["sent_cnt"]), 2),
                        is_synthetic_demo=True,
                        first_seen_at=info["first"],
                        last_seen_at=info["last"],
                    )
                )
            for mid, info in merch_cache.items():
                db.add(
                    Merchant(
                        merchant_id=mid,
                        category=str(info["cat"]),
                        location=str(info["loc"]) if pd.notna(info["loc"]) else None,
                        transaction_count=info["cnt"],
                        total_volume=round(info["vol"], 2),
                        avg_amount=round(info["vol"] / max(1, info["cnt"]), 2),
                        is_synthetic_demo=True,
                    )
                )
            db.flush()

            tx_objs = []
            for idx, row in seed_df.iterrows():
                p = preds[idx]
                anom = p["anomaly"]
                dest_raw = str(row["nameDest"])
                is_merch = dest_raw.startswith("M")
                ts = datetime.fromisoformat(str(row["timestamp"]).replace("Z", "+00:00"))
                prob = float(p["fraud_probability"])
                anom_s = float(anom["normalized_anomaly_score"])
                quick_composite = round(min(1.0, 0.72 * prob + 0.28 * anom_s), 4)
                r_lvl = "HIGH" if quick_composite >= 0.70 or prob >= 0.70 else "MEDIUM" if quick_composite >= 0.35 or prob >= 0.35 else "LOW"

                tx_obj = Transaction(
                    transaction_id=str(row["transaction_id"]),
                    step=int(row["step"]),
                    timestamp=ts,
                    tx_type=str(row["type"]),
                    amount=float(row["amount"]),
                    origin_account_id=str(row["nameOrig"]),
                    dest_account_id=None if is_merch else dest_raw,
                    merchant_id=dest_raw if is_merch else None,
                    oldbalance_org=float(row["oldbalanceOrg"]),
                    newbalance_orig=float(row["newbalanceOrig"]),
                    oldbalance_dest=float(row["oldbalanceDest"]),
                    newbalance_dest=float(row["newbalanceDest"]),
                    location=str(row["location"]) if pd.notna(row.get("location")) else None,
                    device_id=str(row["device_id"]) if pd.notna(row.get("device_id")) else None,
                    ip_address=str(row["ip_address"]) if pd.notna(row.get("ip_address")) else None,
                    is_synthetic_enrichment=bool(row.get("is_synthetic_enrichment", True)),
                    is_fraud_label=int(row["isFraud"]) if pd.notna(row.get("isFraud")) else None,
                    is_flagged_fraud_rule=int(row["isFlaggedFraud"]) if pd.notna(row.get("isFlaggedFraud")) else 0,
                    dataset_split=str(row["dataset_split"]),
                    dataset_version=eval_summary["dataset_version"],
                    fraud_pattern=str(row["fraud_pattern"]) if pd.notna(row.get("fraud_pattern")) else None,
                    latest_fraud_prob=prob,
                    latest_anomaly_score=anom_s,
                    latest_risk_score=quick_composite,
                    latest_risk_level=r_lvl,
                    investigation_status="NONE",
                    extracted_features=p["extracted_features"],
                )
                db.add(tx_obj)
                tx_objs.append((tx_obj, p, anom, quick_composite, r_lvl))
            db.flush()

            for tx_obj, p, anom, quick_composite, r_lvl in tx_objs:
                db.add(
                    ModelPrediction(
                        transaction_ref_id=tx_obj.id,
                        model_version_id=active_mv.id if active_mv else None,
                        model_version_tag=batch_res["model_version"],
                        fraud_probability=float(p["fraud_probability"]),
                        predicted_class=int(p["predicted_class"]),
                        decision_threshold=float(batch_res["decision_threshold"]),
                        risk_category=r_lvl,
                        composite_risk_score=quick_composite,
                        explanation_method="on_demand_shap",
                        latency_ms=batch_res["avg_latency_ms"],
                    )
                )
                db.add(
                    AnomalyResult(
                        transaction_ref_id=tx_obj.id,
                        detector_name="isolation_forest",
                        raw_decision_score=float(anom["raw_decision_score"]),
                        normalized_anomaly_score=float(anom["normalized_anomaly_score"]),
                        is_anomaly=bool(anom["is_anomaly"]),
                        classification=str(anom["classification"]),
                        contributing_signals=anom["contributing_signals"],
                    )
                )
            db.commit()
            print(f"Inserted {len(tx_objs)} scored transactions.")
        else:
            print(f"Transactions already seeded ({existing_tx_cnt} rows).")

        # 4. Build graph & seed 8 initial real LangGraph investigations on top suspicious transactions
        get_graph_engine().build_from_db(db)
        if db.query(Investigation).count() == 0:
            top_susp = (
                db.query(Transaction)
                .filter(Transaction.latest_risk_level == "HIGH")
                .order_by(Transaction.latest_risk_score.desc())
                .limit(8)
                .all()
            )
            statuses = ["Escalated", "Under Review", "Pending", "Pending", "Under Review", "Pending", "Resolved", "False Positive"]
            print(f"Running real LangGraph multi-agent workflow on {len(top_susp)} high-risk transactions...")
            for idx, tx in enumerate(top_susp):
                inv = run_and_persist_investigation(db, tx.transaction_id)
                if idx < len(statuses) and statuses[idx] != "Pending":
                    inv.status = statuses[idx]
                    inv.reviewer_notes = f"Seeded educational review disposition ({statuses[idx]}) for prototype walkthrough."
                    tx.investigation_status = statuses[idx]
                    db.commit()

            write_audit_log(
                db,
                action="DATABASE_SEEDED",
                resource_type="system",
                resource_id=eval_summary["dataset_version"],
                actor_email="system",
                details={"transactions": len(seed_df), "investigations": len(top_susp)},
            )
        print("Database seeding complete!")


if __name__ == "__main__":
    seed_all()
