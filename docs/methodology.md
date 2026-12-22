# Methodology & Responsible AI

## Data Splitting & Leakage Prevention
- Transactions are sorted strictly chronologically (`timestamp`, `step`).
- Split: **70% Train / 15% Validation / 15% Test**.
- `FeatureEngineer` computes causal prior history (never peeking at future rows or target labels) and fits global priors strictly on training data.
- `SMOTE` oversampling (Random Forest candidate) is applied **exclusively** to the training split.
- Probability calibration (`CalibratedClassifierCV` with `FrozenEstimator`, sigmoid/Platt scaling) and decision threshold tuning (maximizing F1) use **only the validation split**.
- Final reported metrics come exclusively from the **held-out test split**.

## Feature Provenance
- **Dataset-native (PaySim schema)**: `amount`, `oldbalance_org`, `newbalance_orig`, `oldbalance_dest`, `newbalance_dest`, `type_*` one-hot indicators.
- **Engineered (causal)**: `log_amount`, cyclical hour encoding, `is_night_hour`, `balance_drain_ratio`, `orig_balance_zero_after`, balance reconciliation errors, account prior count/avg, amount ratio & z-score, `time_since_prev_tx_hours`, trailing `1h` and `24h` velocity, destination inbound frequency, `dest_is_new_for_orig`.
- **Synthetic demo enrichment (absent in raw PaySim)**: `device_id`, `ip_address`, `location`, `merchant_category` — used strictly for graph visualization and UI filtering, NOT fed into the supervised ML model.

## Composite Risk Aggregation
Configurable heuristic weights (default: ML `0.50`, Anomaly `0.20`, Behavioral `0.15`, Graph `0.15`). Missing signals redistribute weight proportionally and elevate the reported uncertainty level. **This composite score is a triage ranking index, NOT a calibrated fraud probability.**
