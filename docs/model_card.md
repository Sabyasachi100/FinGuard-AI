# Model Card — FinGuard AI Fraud Detection Suite

## Intended Use
Educational and research demonstration of end-to-end fraud detection, calibration, explainability, drift monitoring, and multi-agent investigation orchestration. **Not intended for production financial decisioning.**

## Data
- **Default**: Reproducible synthetic PaySim-compatible mobile money dataset (`scripts/generate_synthetic_data.py`), containing realistic class imbalance (~3.6% fraud) across 4 modeled typologies (`account_takeover_drain`, `mule_chain_layering`, `rapid_structuring`, `dormant_reactivation`) plus benign false-positive noise.
- **Optional**: User-supplied PaySim CSV placed manually in `data/raw/`.

## Fairness & Protected Attributes
No protected personal attributes (age, gender, race, religion, nationality, disability, marital status) are collected or used.

## Known Limitations
1. Synthetic datasets simplify real-world adversarial adaptation and customer behavior.
2. Balance reconciliation features can correlate strongly with labeling artifacts in PaySim-like datasets.
3. SHAP attributions reflect statistical correlation, not causal fraud intent.
4. High recall thresholds elevate false-positive review burden; always monitor precision/FPR trade-offs.
5. Exact benchmark metrics for each run are recorded in `ml/artifacts/evaluation_summary.json` and MLflow (`ml/mlruns`).
