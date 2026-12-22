"""Generate real Markdown and JSON model comparison reports from held-out test metrics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def generate_comparison_report(
    eval_summary: dict[str, Any],
    output_dir: Path,
) -> tuple[Path, Path]:
    """Write model_comparison_report.json and model_comparison_report.md from real results."""
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "model_comparison_report.json"
    md_path = output_dir / "model_comparison_report.md"

    json_path.write_text(json.dumps(eval_summary, indent=2, allow_nan=False), encoding="utf-8")

    splits = eval_summary.get("split_sizes", {})
    models = eval_summary.get("models", [])
    active_tag = eval_summary.get("active_version_tag", "")
    anom_stats = eval_summary.get("isolation_forest_summary", {})
    drift = eval_summary.get("drift_report", {})

    lines = [
        "# FinGuard AI — Model Comparison Report",
        "",
        "> **Educational Prototype Notice**: Metrics below are computed strictly on a held-out chronological",
        "> test split from the configured dataset. Synthetic benchmarks validate pipeline correctness and",
        "> comparative model trade-offs; they do **not** represent live commercial fraud-prevention performance.",
        "",
        "## Dataset & Split Summary",
        "",
        f"- **Dataset Version**: `{eval_summary.get('dataset_version')}`",
        f"- **Trained At (UTC)**: `{eval_summary.get('trained_at')}`",
        f"- **Active Selected Model**: **{eval_summary.get('active_model_name')}** (`{active_tag}`)",
        f"- **Chronological Split Sizes**: Train `{splits.get('train', 0):,}` | Validation `{splits.get('val', 0):,}` | Test `{splits.get('test', 0):,}`",
        f"- **Class Imbalance (Fraud Rate)**: Train `{eval_summary.get('train_fraud_rate', 0)*100:.2f}%` | Val `{eval_summary.get('val_fraud_rate', 0)*100:.2f}%` | Test `{eval_summary.get('test_fraud_rate', 0)*100:.2f}%`",
        "- **Leakage Controls**: Causal prior-only feature engineering fitted on training data; `SMOTE` applied exclusively inside training folds; hyperparameter search via chronological `TimeSeriesSplit`; probability calibration and threshold selection performed exclusively on the validation split.",
        "",
        "## Held-Out Test Set Comparison",
        "",
        "| Model | PR-AUC | ROC-AUC | Precision | Recall | F1-Score | Log-Loss | Brier | FPR | FNR | Tuned Thr | Calibrator | Latency (ms/tx) |",
        "|-------|--------|---------|-----------|--------|----------|----------|-------|-----|-----|-----------|------------|-----------------|",
    ]

    for m in models:
        mt = m["metrics"]
        badge = " **[ACTIVE]**" if m["version_tag"] == active_tag else ""
        lines.append(
            f"| {m['model_name']}{badge} | **{mt['pr_auc']:.4f}** | {mt['roc_auc']:.4f} | "
            f"{mt['precision']:.4f} | {mt['recall']:.4f} | {mt['f1_score']:.4f} | "
            f"{mt.get('log_loss', 0.0):.5f} | {mt['brier_score']:.5f} | "
            f"{mt['false_positive_rate']:.4f} | {mt['false_negative_rate']:.4f} | "
            f"{m['decision_threshold']:.3f} | `{m['calibration_method']}` | {mt['inference_latency_ms']:.4f} |"
        )

    lines += [
        "",
        "## Confusion Matrices (Held-Out Test Set @ Validation-Tuned Threshold)",
        "",
        "| Model | TN | FP | FN | TP | F1-Optimal Thr | High-Recall (>=85%) Thr |",
        "|-------|----|----|----|----|----------------|-------------------------|",
    ]
    for m in models:
        cm = m["metrics"]["confusion_matrix"]
        hr = m.get("high_recall_threshold")
        hr_str = f"{hr['threshold']:.3f} (Prec {hr['precision']:.3f}, Rec {hr['recall']:.3f})" if hr else "—"
        lines.append(
            f"| {m['model_name']} | {cm['tn']} | {cm['fp']} | {cm['fn']} | {cm['tp']} | "
            f"{m['decision_threshold']:.3f} | {hr_str} |"
        )

    lines += [
        "",
        "## Hyperparameter Tuning Summary (`TimeSeriesSplit`, scoring=`average_precision`)",
        "",
    ]
    for m in models:
        tun = m.get("tuning_summary") or {}
        lines += [
            f"### {m['model_name']}",
            f"- **CV Best PR-AUC**: `{tun.get('best_cv_pr_auc', 'N/A')}` ({tun.get('n_candidates_evaluated', 0)} candidates × {tun.get('cv_splits', 0)} chronological folds)",
            f"- **Selected Hyperparameters**: `{json.dumps(m.get('hyperparameters', {}))}`",
            f"- **Calibration Selection (Val Brier)**: `{json.dumps(m.get('calibration_comparison', {}))}`",
            f"- **Explainability Method**: `{m.get('explainability', {}).get('method', 'unavailable')}`",
            "",
        ]

    lines += [
        "## Top Global SHAP Feature Importances (Active Model)",
        "",
        "| Rank | Feature | Mean |SHAP| | Mean Signed SHAP | Origin |",
        "|------|---------|-------------|------------------|--------|",
    ]
    active_m = next((m for m in models if m["version_tag"] == active_tag), models[0] if models else None)
    prov = eval_summary.get("feature_provenance", {})
    if active_m:
        for idx, fi in enumerate((active_m.get("explainability") or {}).get("feature_importance", [])[:12], start=1):
            origin = prov.get(fi["feature"], {}).get("origin", "unknown")
            lines.append(
                f"| {idx} | `{fi['feature']}` | {fi['mean_abs_shap']:.5f} | {fi['mean_signed_shap']:+.5f} | `{origin}` |"
            )

    lines += [
        "",
        "> *Interpretation Note*: SHAP values quantify statistical model attribution relative to baseline — they reflect correlation, not causal fraud intent.",
        "",
        "## Unsupervised Anomaly Detection (Isolation Forest — Independent)",
        "",
    ]
    if anom_stats:
        lines += [
            f"- **Contamination Parameter**: `{anom_stats.get('contamination')}`",
            f"- **Test Transactions Evaluated**: `{anom_stats.get('test_count')}`",
            f"- **Flagged as Anomalous (`Unusual` / `Highly Unusual`)**: `{anom_stats.get('flagged_anomaly_count')}` ({anom_stats.get('flagged_anomaly_rate', 0)*100:.2f}%)",
            f"- **Reference Overlap with Fraud Labels** (diagnostic only): Precision `{anom_stats.get('label_overlap_precision', 0):.4f}`, Recall `{anom_stats.get('label_overlap_recall', 0):.4f}`",
            "- *Important*: Anomaly detection is kept strictly separate from supervised fraud classification. An unusual transaction is not automatically fraudulent.",
            "",
        ]

    lines += [
        "## Data Drift Check (Train Reference vs Test Window)",
        "",
        f"- **Overall Status**: `{drift.get('overall_status', 'unknown')}`",
    ]
    if drift.get("prediction_drift"):
        pd_info = drift["prediction_drift"]
        lines.append(
            f"- **Prediction Distribution PSI**: `{pd_info.get('psi')}` (`{pd_info.get('status')}` | ref mean `{pd_info.get('ref_mean_prob')}` vs cur mean `{pd_info.get('cur_mean_prob')}`)"
        )
    lines += [
        f"- *{drift.get('caveat', '')}*",
        "",
        "## Saved Artifacts",
        "",
        "- `ml/artifacts/finguard_model_bundle.joblib` — active serving bundle (feature engineer + calibrator + model + Isolation Forest + drift reference)",
        "- `ml/artifacts/preprocessing_pipeline.joblib` — fitted `FeatureEngineer` + feature provenance metadata",
        "- `ml/artifacts/isolation_forest.joblib` — standalone unsupervised `AnomalyDetector`",
        "- `ml/artifacts/models/*.joblib` — individual tuned & calibrated classifiers (`logistic_regression`, `random_forest`, `xgboost`)",
        "- `ml/artifacts/evaluation_summary.json` — API-ready evaluation payload + held-out probabilities",
        "- `ml/evaluation/model_comparison_report.md` & `.json` — this report",
    ]

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return md_path, json_path
