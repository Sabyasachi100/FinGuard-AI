# Placing the PaySim Dataset (Optional)

FinGuard AI supports the publicly available **PaySim synthetic mobile money transaction dataset** (`PS_20174392719_1491204439457_log.csv`).

## Manual Download Instructions
Because automated downloads from untrusted or gated sources are intentionally disabled:
1. Visit Kaggle and search for **"PaySim Synthetic Financial Datasets For Fraud Detection"** (`ealaxi/paysim1`).
2. Download the archive and extract `PS_20174392719_1491204439457_log.csv` into this directory (`data/raw/`).
3. Run the training script:
   ```bash
   python scripts/train_models.py --dataset data/raw/PS_20174392719_1491204439457_log.csv --sample-size 100000
   ```

## Default Reproducible Fallback
When no PaySim CSV is placed in `data/raw/`, FinGuard AI uses its built-in **synthetic mobile money dataset generator** (`backend/app/ml/data_generator.py`), which preserves the PaySim schema (`step`, `type`, `amount`, `nameOrig`, `oldbalanceOrg`, `newbalanceOrig`, `nameDest`, `oldbalanceDest`, `newbalanceDest`, `isFraud`, `isFlaggedFraud`) and adds clearly labeled simulated demonstration fields (`device_id`, `ip_address`, `location`) for graph visualization.

> **Disclaimer**: Neither PaySim nor the built-in generator represents real PayPal or commercial banking customer transactions. This is strictly an educational and research prototype.
