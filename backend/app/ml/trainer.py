"""Complete FinGuard AI ML training pipeline.

Features:
  1. PaySim-compatible schema validation, deduplication & cleaning
  2. Strict chronological train / validation / test split (no future leakage)
  3. Causal historical feature engineering fitted ONLY on training data
  4. Chronological TimeSeriesSplit hyperparameter tuning (scoring=average_precision)
     for Logistic Regression, Random Forest (SMOTE inside train folds only), and XGBoost
  5. Probability calibration comparison (raw vs sigmoid/Platt vs isotonic on val split)
  6. Validation-set threshold optimization (F1-optimal + high-recall operating point)
  7. Held-out test evaluation (PR-AUC, ROC-AUC, Precision, Recall, F1, Log-Loss, Brier,
     FPR, FNR, confusion matrix, ROC/PR curves, reliability bins, latency)
  8. Independent Isolation Forest anomaly detector + diagnostic overlap stats
  9. Global SHAP explainability + feature provenance
 10. Individual model & preprocessing artifact persistence + MLflow logging
 11. Real Markdown & JSON model comparison reports in ml/evaluation/
"""

from __future__ import annotations

import json
import logging
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import ParameterGrid, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.ml.anomaly import AnomalyDetector
from app.ml.evaluation_report import generate_comparison_report
from app.ml.explainability import ModelExplainer
from app.ml.features import FEATURE_COLUMNS, FEATURE_PROVENANCE, FeatureEngineer
from app.ml.preprocessing import chronological_split, clean_transactions, compute_data_quality_report
from app.monitoring.drift import build_reference_profile, compute_drift_report
from app.monitoring.mlflow_tracker import log_training_run

logger = logging.getLogger("finguard.trainer")


def _safe_float(val: float, default: float = 0.0, clip_unit: bool = False) -> float:
    f = float(val)
    if math.isnan(f):
        return default
    if math.isinf(f):
        return 1.0 if f > 0 else 0.0
    if clip_unit:
        return float(np.clip(f, 0.0, 1.0))
    return f


def _downsample_curve(xs: np.ndarray, ys: np.ndarray, ts: np.ndarray | None = None, max_pts: int = 60) -> list[dict]:
    n = len(xs)
    if n == 0:
        return []
    idx = np.linspace(0, n - 1, min(max_pts, n), dtype=int)
    pts = []
    for i in idx:
        row: dict[str, float] = {
            "x": round(_safe_float(xs[i]), 4),
            "y": round(_safe_float(ys[i]), 4),
        }
        if ts is not None and i < len(ts):
            row["threshold"] = round(_safe_float(ts[i], clip_unit=True), 4)
        pts.append(row)
    return pts


def _apply_smote_if_available(x_train: pd.DataFrame, y_train: np.ndarray, seed: int = 42):
    try:
        from imblearn.over_sampling import SMOTE

        pos_count = int(y_train.sum())
        if pos_count >= 6:
            k = min(5, pos_count - 1)
            sm = SMOTE(sampling_strategy=0.25, k_neighbors=k, random_state=seed)
            x_res, y_res = sm.fit_resample(x_train, y_train)
            return pd.DataFrame(x_res, columns=x_train.columns), np.asarray(y_res), True
    except Exception as exc:
        logger.warning("SMOTE unavailable (%s); continuing without oversampling.", exc)
    return x_train, y_train, False


def _tune_chronological(
    name: str,
    builder_fn,
    param_grid: dict[str, list[Any]],
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    use_smote_in_fold: bool = False,
    n_splits: int = 3,
    seed: int = 42,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Evaluate parameter candidates using chronological TimeSeriesSplit on PR-AUC."""
    candidates = list(ParameterGrid(param_grid))
    tscv = TimeSeriesSplit(n_splits=n_splits)

    best_score = -1.0
    best_params = candidates[0]
    history = []

    for params in candidates:
        fold_scores = []
        for tr_idx, va_idx in tscv.split(x_train):
            x_f_tr, y_f_tr = x_train.iloc[tr_idx], y_train[tr_idx]
            x_f_va, y_f_va = x_train.iloc[va_idx], y_train[va_idx]
            if len(np.unique(y_f_tr)) < 2 or len(np.unique(y_f_va)) < 2:
                continue
            if use_smote_in_fold:
                x_f_tr, y_f_tr, _ = _apply_smote_if_available(x_f_tr, y_f_tr, seed=seed)
            model = builder_fn(params)
            model.fit(x_f_tr, y_f_tr)
            probs = model.predict_proba(x_f_va)[:, 1]
            fold_scores.append(float(average_precision_score(y_f_va, probs)))

        mean_ap = float(np.mean(fold_scores)) if fold_scores else 0.0
        history.append({"params": {k: (str(v) if isinstance(v, (bool,)) else v) for k, v in params.items()}, "cv_pr_auc": round(mean_ap, 4)})
        if mean_ap > best_score:
            best_score = mean_ap
            best_params = dict(params)

    logger.info("Tuning %s complete: best CV PR-AUC=%.4f | params=%s", name, best_score, best_params)
    return best_params, {
        "cv_splits": n_splits,
        "n_candidates_evaluated": len(candidates),
        "best_cv_pr_auc": round(best_score, 4),
        "trials": history,
    }


def _select_best_calibrator(
    base_estimator: Any,
    x_val: pd.DataFrame,
    y_val: np.ndarray,
) -> tuple[Any, bool, str, dict[str, float]]:
    """Compare raw vs sigmoid (Platt) vs isotonic calibration by validation Brier score."""
    raw_probs = np.clip(base_estimator.predict_proba(x_val)[:, 1], 1e-6, 1 - 1e-6)
    comparison: dict[str, float] = {
        "none": round(float(brier_score_loss(y_val, raw_probs)), 5)
    }
    if len(np.unique(y_val)) < 2 or int(y_val.sum()) < 8:
        return base_estimator, False, "none", comparison

    best_model = base_estimator
    best_method = "none"
    best_brier = comparison["none"]

    for method, label in [("sigmoid", "sigmoid_platt"), ("isotonic", "isotonic")]:
        try:
            cal = CalibratedClassifierCV(FrozenEstimator(base_estimator), method=method)
            cal.fit(x_val, y_val)
            p = np.clip(cal.predict_proba(x_val)[:, 1], 1e-6, 1 - 1e-6)
            brier = float(brier_score_loss(y_val, p))
            comparison[label] = round(brier, 5)
            if brier < best_brier:
                best_brier = brier
                best_model = cal
                best_method = label
        except Exception as exc:
            logger.warning("Calibration method %s skipped (%s).", method, exc)

    return best_model, best_method != "none", best_method, comparison


def tune_threshold_on_validation(
    y_val: np.ndarray,
    probs_val: np.ndarray,
    min_recall_target: float = 0.85,
) -> tuple[float, list[dict], dict[str, float] | None]:
    """Select F1-optimal threshold and a high-recall operating point strictly on val split."""
    best_t = 0.5
    best_f1 = -1.0
    best_hr: dict[str, float] | None = None
    sweep: list[dict] = []

    for t in np.linspace(0.05, 0.95, 37):
        preds = (probs_val >= t).astype(int)
        p = float(precision_score(y_val, preds, zero_division=0))
        r = float(recall_score(y_val, preds, zero_division=0))
        f1 = float(f1_score(y_val, preds, zero_division=0))
        row = {
            "threshold": round(float(t), 3),
            "precision": round(p, 4),
            "recall": round(r, 4),
            "f1": round(f1, 4),
        }
        sweep.append(row)
        if f1 > best_f1:
            best_f1 = f1
            best_t = float(t)
        if r >= min_recall_target:
            if best_hr is None or p > best_hr["precision"]:
                best_hr = row

    return round(best_t, 3), sweep, best_hr


def evaluate_binary_classifier(
    y_true: np.ndarray,
    probs: np.ndarray,
    threshold: float,
    latency_ms: float,
) -> dict:
    probs_safe = np.clip(np.asarray(probs, dtype=float), 1e-6, 1 - 1e-6)
    preds = (probs_safe >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    fpr_val = float(fp / max(1, fp + tn))
    fnr_val = float(fn / max(1, fn + tp))

    has_both = len(np.unique(y_true)) > 1
    roc_auc = float(roc_auc_score(y_true, probs_safe)) if has_both else 0.0
    pr_auc = float(average_precision_score(y_true, probs_safe)) if has_both else 0.0
    brier = float(brier_score_loss(y_true, probs_safe))
    ll = float(log_loss(y_true, probs_safe, labels=[0, 1]))

    if has_both:
        fpr_curve, tpr_curve, roc_thr = roc_curve(y_true, probs_safe)
        prec_curve, rec_curve, pr_thr = precision_recall_curve(y_true, probs_safe)
        prob_true, prob_pred = calibration_curve(y_true, probs_safe, n_bins=8, strategy="quantile")
        cal_bins = [
            {"mean_predicted": round(_safe_float(mp), 4), "fraction_positive": round(_safe_float(fp_b), 4)}
            for mp, fp_b in zip(prob_pred, prob_true)
        ]
    else:
        fpr_curve = tpr_curve = roc_thr = np.array([])
        prec_curve = rec_curve = pr_thr = np.array([])
        cal_bins = []

    return {
        "sample_count": int(len(y_true)),
        "positive_count": int(y_true.sum()),
        "threshold": round(float(threshold), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "log_loss": round(ll, 5),
        "brier_score": round(brier, 5),
        "false_positive_rate": round(fpr_val, 4),
        "false_negative_rate": round(fnr_val, 4),
        "inference_latency_ms": round(float(latency_ms), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "roc_curve": _downsample_curve(fpr_curve, tpr_curve, roc_thr),
        "pr_curve": _downsample_curve(rec_curve, prec_curve, np.append(pr_thr, 1.0)),
        "calibration_curve": cal_bins,
    }


def _xgb_available() -> bool:
    try:
        import xgboost  # noqa: F401

        return True
    except Exception:
        return False


def train_pipeline(
    raw_df: pd.DataFrame,
    artifacts_dir: Path,
    dataset_version: str = "synthetic-paysim-v1",
    mlflow_tracking_uri: str | None = None,
    evaluation_dir: Path | None = None,
    enable_tuning: bool = True,
    seed: int = 42,
) -> dict:
    """Execute end-to-end training, tuning, calibration, evaluation, explainability, drift & reporting."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    models_dir = artifacts_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    eval_dir = evaluation_dir or (artifacts_dir.parent / "evaluation")

    logger.info("Starting FinGuard AI training pipeline on %d records (%s)...", len(raw_df), dataset_version)

    clean_df = clean_transactions(raw_df)
    quality_report = compute_data_quality_report(clean_df, dataset_version=dataset_version)
    labeled_df = clean_df[clean_df["isFraud"].notna()].copy()
    if len(labeled_df) < 100:
        raise ValueError("Need at least 100 labeled transactions for model training.")

    labeled_df["isFraud"] = labeled_df["isFraud"].astype(int)
    train_df, val_df, test_df = chronological_split(labeled_df, train_ratio=0.70, val_ratio=0.15)

    y_train = train_df["isFraud"].to_numpy()
    y_val = val_df["isFraud"].to_numpy()
    y_test = test_df["isFraud"].to_numpy()

    # Leak-free causal feature engineering (fitted strictly on training split)
    fe = FeatureEngineer()
    x_train = fe.transform_train_causal(train_df)
    x_val = fe.transform(val_df, causal_roll_forward=True, update_state=False)
    x_test = fe.transform(test_df, causal_roll_forward=True, update_state=False)

    # Save standalone preprocessing pipeline artifact
    preproc_path = artifacts_dir / "preprocessing_pipeline.joblib"
    joblib.dump(
        {
            "feature_engineer": fe,
            "feature_columns": FEATURE_COLUMNS,
            "feature_provenance": FEATURE_PROVENANCE,
            "dataset_version": dataset_version,
            "fitted_on_rows": len(train_df),
        },
        preproc_path,
    )

    neg_count = max(1, int((y_train == 0).sum()))
    pos_count = max(1, int((y_train == 1).sum()))
    scale_pos_weight = round(float(neg_count / pos_count), 3)

    # Fit independent unsupervised Isolation Forest on training features only
    logger.info("Fitting independent Isolation Forest anomaly detector...")
    contamination = round(float(np.clip(y_train.mean() * 1.4, 0.02, 0.12)), 4)
    anomaly_detector = AnomalyDetector(contamination=contamination, random_state=seed)
    anomaly_detector.fit(x_train)
    anom_test_results = anomaly_detector.score_dataframe(x_test)
    anom_preds = np.array([1 if r["is_anomaly"] else 0 for r in anom_test_results], dtype=int)
    iso_summary = {
        "contamination": contamination,
        "test_count": int(len(x_test)),
        "flagged_anomaly_count": int(anom_preds.sum()),
        "flagged_anomaly_rate": round(float(anom_preds.mean()), 4),
        "label_overlap_precision": round(float(precision_score(y_test, anom_preds, zero_division=0)), 4),
        "label_overlap_recall": round(float(recall_score(y_test, anom_preds, zero_division=0)), 4),
    }
    iso_path = artifacts_dir / "isolation_forest.joblib"
    joblib.dump(anomaly_detector, iso_path)

    # Candidate definitions with compact chronological tuning grids
    has_xgb = _xgb_available()

    def _build_lr(p: dict[str, Any]):
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=p["C"], max_iter=1000, class_weight="balanced", random_state=seed)),
            ]
        )

    def _build_rf(p: dict[str, Any]):
        return RandomForestClassifier(
            n_estimators=p["n_estimators"],
            max_depth=p["max_depth"],
            min_samples_leaf=p["min_samples_leaf"],
            class_weight="balanced_subsample",
            random_state=seed,
            n_jobs=-1,
        )

    def _build_xgb(p: dict[str, Any]):
        if has_xgb:
            from xgboost import XGBClassifier

            return XGBClassifier(
                n_estimators=p["n_estimators"],
                max_depth=p["max_depth"],
                learning_rate=p["learning_rate"],
                subsample=0.85,
                colsample_bytree=0.85,
                min_child_weight=3,
                reg_lambda=p["reg_lambda"],
                scale_pos_weight=scale_pos_weight,
                eval_metric="logloss",
                random_state=seed,
                n_jobs=-1,
            )
        return HistGradientBoostingClassifier(
            max_iter=p["n_estimators"],
            max_depth=p["max_depth"],
            learning_rate=p["learning_rate"],
            l2_regularization=p["reg_lambda"],
            class_weight="balanced",
            random_state=seed,
        )

    specs = [
        {
            "key": "logistic_regression",
            "display_name": "Logistic Regression",
            "algorithm": "logistic_regression",
            "builder": _build_lr,
            "default_params": {"C": 0.5},
            "grid": {"C": [0.1, 0.5, 1.5, 4.0]},
            "use_smote": False,
        },
        {
            "key": "random_forest",
            "display_name": "Random Forest (SMOTE)",
            "algorithm": "random_forest",
            "builder": _build_rf,
            "default_params": {"n_estimators": 200, "max_depth": 12, "min_samples_leaf": 3},
            "grid": {"n_estimators": [160, 240], "max_depth": [10, 14], "min_samples_leaf": [2, 4]},
            "use_smote": True,
        },
        {
            "key": "xgboost",
            "display_name": "XGBoost" if has_xgb else "HistGradientBoosting",
            "algorithm": "xgboost" if has_xgb else "hist_gradient_boosting",
            "builder": _build_xgb,
            "default_params": {"n_estimators": 200, "max_depth": 5, "learning_rate": 0.06, "reg_lambda": 2.0},
            "grid": {
                "n_estimators": [180, 260],
                "max_depth": [4, 6],
                "learning_rate": [0.05, 0.09],
                "reg_lambda": [2.0],
            },
            "use_smote": False,
        },
    ]

    model_results: list[dict] = []
    fitted_artifacts: dict[str, dict] = {}
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d%H%M")

    for spec in specs:
        if enable_tuning and len(x_train) >= 120:
            best_params, tuning_summary = _tune_chronological(
                name=spec["display_name"],
                builder_fn=spec["builder"],
                param_grid=spec["grid"],
                x_train=x_train,
                y_train=y_train,
                use_smote_in_fold=spec["use_smote"],
                n_splits=3,
                seed=seed,
            )
        else:
            best_params = dict(spec["default_params"])
            tuning_summary = {"cv_splits": 0, "n_candidates_evaluated": 0, "best_cv_pr_auc": None, "trials": []}

        # Fit final base model on full training split (SMOTE strictly on train)
        if spec["use_smote"]:
            x_tr_fit, y_tr_fit, used_smote = _apply_smote_if_available(x_train, y_train, seed=seed)
        else:
            x_tr_fit, y_tr_fit, used_smote = x_train, y_train, False

        display_name = (
            spec["display_name"]
            if (not spec["use_smote"] or used_smote)
            else "Random Forest"
        )
        base = spec["builder"](best_params)
        base.fit(x_tr_fit, y_tr_fit)

        # Compare calibration strategies strictly on validation split
        cal_model, is_cal, cal_method, cal_cmp = _select_best_calibrator(base, x_val, y_val)

        # Tune decision threshold strictly on validation split
        val_probs = cal_model.predict_proba(x_val)[:, 1]
        best_threshold, threshold_sweep, hr_threshold = tune_threshold_on_validation(y_val, val_probs)

        # Held-out chronological test evaluation + per-tx latency
        t0 = time.perf_counter()
        test_probs = cal_model.predict_proba(x_test)[:, 1]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        per_tx_ms = elapsed_ms / max(1, len(x_test))

        metrics = evaluate_binary_classifier(y_test, test_probs, best_threshold, per_tx_ms)
        default_metrics = evaluate_binary_classifier(y_test, test_probs, 0.5, per_tx_ms)

        # Global SHAP / feature importance
        explainer = ModelExplainer(base, FEATURE_COLUMNS, x_train)
        global_exp = explainer.explain_global(x_test, top_k=15)

        version_tag = f"{spec['algorithm']}-{stamp}"
        full_params = {
            **best_params,
            "smote": used_smote,
            **({"scale_pos_weight": scale_pos_weight} if spec["key"] == "xgboost" and has_xgb else {}),
        }

        # Persist individual model artifact
        indiv_path = models_dir / f"{spec['key']}.joblib"
        joblib.dump(
            {
                "version_tag": version_tag,
                "model_name": display_name,
                "algorithm": spec["algorithm"],
                "base_model": base,
                "calibrated_model": cal_model,
                "is_calibrated": is_cal,
                "calibration_method": cal_method,
                "decision_threshold": best_threshold,
                "hyperparameters": full_params,
                "feature_names": FEATURE_COLUMNS,
            },
            indiv_path,
        )

        mlflow_run_id = log_training_run(
            tracking_uri=mlflow_tracking_uri,
            run_name=version_tag,
            params={
                "algorithm": spec["algorithm"],
                "dataset_version": dataset_version,
                "calibration": cal_method,
                "threshold": best_threshold,
                "cv_best_pr_auc": tuning_summary.get("best_cv_pr_auc"),
                **{k: str(v) for k, v in full_params.items()},
            },
            metrics={
                "test_pr_auc": metrics["pr_auc"],
                "test_roc_auc": metrics["roc_auc"],
                "test_precision": metrics["precision"],
                "test_recall": metrics["recall"],
                "test_f1": metrics["f1_score"],
                "test_log_loss": metrics["log_loss"],
                "test_brier": metrics["brier_score"],
                "test_fpr": metrics["false_positive_rate"],
                "latency_ms": metrics["inference_latency_ms"],
            },
            tags={"project": "FinGuard AI", "split": "chronological_70_15_15", "tuned": str(enable_tuning)},
        )

        rec = {
            "key": spec["key"],
            "version_tag": version_tag,
            "model_name": display_name,
            "algorithm": spec["algorithm"],
            "is_calibrated": is_cal,
            "calibration_method": cal_method,
            "calibration_comparison": cal_cmp,
            "decision_threshold": best_threshold,
            "high_recall_threshold": hr_threshold,
            "threshold_sweep": threshold_sweep,
            "tuning_summary": tuning_summary,
            "hyperparameters": full_params,
            "metrics": metrics,
            "default_threshold_metrics": {
                "threshold": 0.5,
                "precision": default_metrics["precision"],
                "recall": default_metrics["recall"],
                "f1_score": default_metrics["f1_score"],
                "false_positive_rate": default_metrics["false_positive_rate"],
            },
            "explainability": global_exp,
            "artifact_path": str(indiv_path),
            "mlflow_run_id": mlflow_run_id,
            "test_probs": [round(_safe_float(p, clip_unit=True), 5) for p in test_probs],
        }
        model_results.append(rec)
        fitted_artifacts[spec["key"]] = {
            "base_model": base,
            "calibrated_model": cal_model,
            "version_tag": version_tag,
            "algorithm": spec["algorithm"],
            "model_name": display_name,
            "threshold": best_threshold,
            "is_calibrated": is_cal,
            "calibration_method": cal_method,
        }

    # Select winner on PR-AUC (primary imbalanced fraud metric), tie-break F1
    model_results.sort(key=lambda r: (r["metrics"]["pr_auc"], r["metrics"]["f1_score"]), reverse=True)
    best_rec = model_results[0]
    best_key = best_rec["key"]
    best_artifact = fitted_artifacts[best_key]

    # Build drift reference profile (train) vs current (test)
    ref_probs = best_artifact["calibrated_model"].predict_proba(x_train)[:, 1]
    cur_probs = best_artifact["calibrated_model"].predict_proba(x_test)[:, 1]
    ref_profile = build_reference_profile(x_train, ref_probs, FEATURE_COLUMNS[:14])
    drift_report = compute_drift_report(ref_profile, x_test, cur_probs)

    bundle = {
        "active_key": best_key,
        "version_tag": best_artifact["version_tag"],
        "model_name": best_artifact["model_name"],
        "algorithm": best_artifact["algorithm"],
        "is_calibrated": best_artifact["is_calibrated"],
        "calibration_method": best_artifact["calibration_method"],
        "decision_threshold": best_artifact["threshold"],
        "dataset_version": dataset_version,
        "feature_names": FEATURE_COLUMNS,
        "feature_provenance": FEATURE_PROVENANCE,
        "feature_engineer": fe,
        "base_model": best_artifact["base_model"],
        "calibrated_model": best_artifact["calibrated_model"],
        "anomaly_detector": anomaly_detector,
        "background_sample": x_train.sample(n=min(150, len(x_train)), random_state=seed),
        "reference_profile": ref_profile,
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }
    bundle_path = artifacts_dir / "finguard_model_bundle.joblib"
    joblib.dump(bundle, bundle_path)

    eval_summary = {
        "active_version_tag": best_rec["version_tag"],
        "active_model_name": best_rec["model_name"],
        "dataset_version": dataset_version,
        "trained_at": bundle["trained_at"],
        "split_sizes": {"train": len(train_df), "val": len(val_df), "test": len(test_df)},
        "train_fraud_rate": round(float(y_train.mean()), 5),
        "val_fraud_rate": round(float(y_val.mean()), 5),
        "test_fraud_rate": round(float(y_test.mean()), 5),
        "feature_provenance": FEATURE_PROVENANCE,
        "isolation_forest_summary": iso_summary,
        "models": [{k: v for k, v in r.items() if k != "test_probs"} for r in model_results],
        "held_out_eval": {
            "y_true": [int(y) for y in y_test],
            "probabilities": best_rec["test_probs"],
        },
        "quality_report": quality_report,
        "drift_report": drift_report,
        "bundle_path": str(bundle_path),
        "preprocessing_path": str(preproc_path),
        "isolation_forest_path": str(iso_path),
    }

    summary_path = artifacts_dir / "evaluation_summary.json"
    summary_path.write_text(json.dumps(eval_summary, indent=2, allow_nan=False), encoding="utf-8")

    # Write real Markdown & JSON model comparison report
    md_path, rep_json_path = generate_comparison_report(eval_summary, eval_dir)
    logger.info("Saved comparison reports to %s and %s", md_path, rep_json_path)

    logger.info(
        "Training complete! Best model: %s | PR-AUC=%.4f | ROC-AUC=%.4f | F1=%.4f | Thr=%.3f | Cal=%s",
        best_rec["model_name"],
        best_rec["metrics"]["pr_auc"],
        best_rec["metrics"]["roc_auc"],
        best_rec["metrics"]["f1_score"],
        best_rec["decision_threshold"],
        best_rec["calibration_method"],
    )
    return eval_summary
