# FinGuard AI — Model Comparison Report

> **Educational Prototype Notice**: Metrics below are computed strictly on a held-out chronological
> test split from the configured dataset. Synthetic benchmarks validate pipeline correctness and
> comparative model trade-offs; they do **not** represent live commercial fraud-prevention performance.

## Dataset & Split Summary

- **Dataset Version**: `synthetic-paysim-v1`
- **Trained At (UTC)**: `2026-12-22T19:58:54.540135+00:00`
- **Active Selected Model**: **XGBoost** (`xgboost-202612221957`)
- **Chronological Split Sizes**: Train `8,478` | Validation `1,817` | Test `1,817`
- **Class Imbalance (Fraud Rate)**: Train `3.75%` | Val `3.41%` | Test `3.52%`
- **Leakage Controls**: Causal prior-only feature engineering fitted on training data; `SMOTE` applied exclusively inside training folds; hyperparameter search via chronological `TimeSeriesSplit`; probability calibration and threshold selection performed exclusively on the validation split.

## Held-Out Test Set Comparison

| Model | PR-AUC | ROC-AUC | Precision | Recall | F1-Score | Log-Loss | Brier | FPR | FNR | Tuned Thr | Calibrator | Latency (ms/tx) |
|-------|--------|---------|-----------|--------|----------|----------|-------|-----|-----|-----------|------------|-----------------|
| XGBoost **[ACTIVE]** | **0.9135** | 0.9716 | 0.9483 | 0.8594 | 0.9016 | 0.04126 | 0.00627 | 0.0017 | 0.1406 | 0.275 | `isotonic` | 0.0042 |
| Logistic Regression | **0.8590** | 0.9843 | 0.8571 | 0.8438 | 0.8504 | 0.04938 | 0.00841 | 0.0051 | 0.1562 | 0.275 | `isotonic` | 0.0017 |
| Random Forest (SMOTE) | **0.8442** | 0.9683 | 0.9423 | 0.7656 | 0.8448 | 0.06273 | 0.00844 | 0.0017 | 0.2344 | 0.350 | `isotonic` | 0.0426 |

## Confusion Matrices (Held-Out Test Set @ Validation-Tuned Threshold)

| Model | TN | FP | FN | TP | F1-Optimal Thr | High-Recall (>=85%) Thr |
|-------|----|----|----|----|----------------|-------------------------|
| XGBoost | 1750 | 3 | 9 | 55 | 0.275 | 0.775 (Prec 1.000, Rec 0.887) |
| Logistic Regression | 1744 | 9 | 10 | 54 | 0.275 | 0.575 (Prec 1.000, Rec 0.855) |
| Random Forest (SMOTE) | 1750 | 3 | 15 | 49 | 0.350 | 0.725 (Prec 1.000, Rec 0.855) |

## Hyperparameter Tuning Summary (`TimeSeriesSplit`, scoring=`average_precision`)

### XGBoost
- **CV Best PR-AUC**: `0.9579` (8 candidates × 3 chronological folds)
- **Selected Hyperparameters**: `{"learning_rate": 0.05, "max_depth": 6, "n_estimators": 180, "reg_lambda": 2.0, "smote": false, "scale_pos_weight": 25.66}`
- **Calibration Selection (Val Brier)**: `{"none": 0.00268, "sigmoid_platt": 0.00261, "isotonic": 0.00219}`
- **Explainability Method**: `shap_tree`

### Logistic Regression
- **CV Best PR-AUC**: `0.8624` (4 candidates × 3 chronological folds)
- **Selected Hyperparameters**: `{"C": 4.0, "smote": false}`
- **Calibration Selection (Val Brier)**: `{"none": 0.02082, "sigmoid_platt": 0.00467, "isotonic": 0.00323}`
- **Explainability Method**: `shap_linear`

### Random Forest (SMOTE)
- **CV Best PR-AUC**: `0.9281` (8 candidates × 3 chronological folds)
- **Selected Hyperparameters**: `{"max_depth": 14, "min_samples_leaf": 4, "n_estimators": 240, "smote": true}`
- **Calibration Selection (Val Brier)**: `{"none": 0.0048, "sigmoid_platt": 0.00318, "isotonic": 0.00266}`
- **Explainability Method**: `shap_tree`

## Top Global SHAP Feature Importances (Active Model)

| Rank | Feature | Mean |SHAP| | Mean Signed SHAP | Origin |
|------|---------|-------------|------------------|--------|
| 1 | `amount` | 2.31532 | -2.13496 | `dataset_native` |
| 2 | `newbalance_dest` | 0.92808 | -0.90677 | `dataset_native` |
| 3 | `log_amount` | 0.61440 | -0.56673 | `engineered` |
| 4 | `dest_balance_error` | 0.61055 | -0.28414 | `engineered` |
| 5 | `oldbalance_dest` | 0.37986 | -0.35467 | `dataset_native` |
| 6 | `type_TRANSFER` | 0.33500 | -0.27510 | `dataset_native_onehot` |
| 7 | `type_CASH_OUT` | 0.32878 | -0.17251 | `dataset_native_onehot` |
| 8 | `merchant_avg_amount` | 0.31487 | -0.21179 | `engineered` |
| 9 | `balance_drain_ratio` | 0.31297 | -0.25065 | `engineered` |
| 10 | `time_since_prev_tx_hours` | 0.30498 | -0.28755 | `engineered` |
| 11 | `newbalance_orig` | 0.26777 | -0.26074 | `dataset_native` |
| 12 | `amount_ratio_to_acct_avg` | 0.24861 | -0.23628 | `engineered` |

> *Interpretation Note*: SHAP values quantify statistical model attribution relative to baseline — they reflect correlation, not causal fraud intent.

## Unsupervised Anomaly Detection (Isolation Forest — Independent)

- **Contamination Parameter**: `0.0525`
- **Test Transactions Evaluated**: `1817`
- **Flagged as Anomalous (`Unusual` / `Highly Unusual`)**: `258` (14.20%)
- **Reference Overlap with Fraud Labels** (diagnostic only): Precision `0.1744`, Recall `0.7031`
- *Important*: Anomaly detection is kept strictly separate from supervised fraud classification. An unusual transaction is not automatically fraudulent.

## Data Drift Check (Train Reference vs Test Window)

- **Overall Status**: `significant_drift`
- **Prediction Distribution PSI**: `0.23308` (`moderate_shift` | ref mean `0.04066` vs cur mean `0.03127`)
- *Distribution shifts (PSI / KS) do not by themselves prove model accuracy degradation; ground-truth labels are required to verify performance impact.*

## Saved Artifacts

- `ml/artifacts/finguard_model_bundle.joblib` — active serving bundle (feature engineer + calibrator + model + Isolation Forest + drift reference)
- `ml/artifacts/preprocessing_pipeline.joblib` — fitted `FeatureEngineer` + feature provenance metadata
- `ml/artifacts/isolation_forest.joblib` — standalone unsupervised `AnomalyDetector`
- `ml/artifacts/models/*.joblib` — individual tuned & calibrated classifiers (`logistic_regression`, `random_forest`, `xgboost`)
- `ml/artifacts/evaluation_summary.json` — API-ready evaluation payload + held-out probabilities
- `ml/evaluation/model_comparison_report.md` & `.json` — this report
