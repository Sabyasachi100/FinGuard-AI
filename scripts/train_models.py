"""CLI script to train, calibrate, evaluate, explain, and persist FinGuard AI ML models."""

import argparse
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "backend"))

from app.core.config import get_settings  # noqa: E402
from app.core.logging_config import configure_logging  # noqa: E402
from app.ml.data_generator import save_synthetic_dataset  # noqa: E402
from app.ml.trainer import train_pipeline  # noqa: E402


def main():
    configure_logging()
    parser = argparse.ArgumentParser(description="Train FinGuard AI fraud detection models.")
    parser.add_argument("--dataset", type=str, default=None, help="Path to PaySim or synthetic CSV.")
    parser.add_argument("--sample-size", type=int, default=None, help="Optional cap for huge PaySim files.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    settings = get_settings()
    raw_paysim = REPO_ROOT / "data" / "raw" / "PS_20174392719_1491204439457_log.csv"
    sample_csv = REPO_ROOT / "data" / "sample" / "synthetic_paysim_sample.csv"

    if args.dataset:
        csv_path = Path(args.dataset)
        dataset_version = f"custom-{csv_path.stem}"
    elif raw_paysim.exists():
        csv_path = raw_paysim
        dataset_version = "paysim-raw-v1"
    else:
        if not sample_csv.exists():
            print("No PaySim CSV found in data/raw/. Generating reproducible synthetic dataset...")
            save_synthetic_dataset(sample_csv, n_transactions=12000, seed=args.seed)
        csv_path = sample_csv
        dataset_version = "synthetic-paysim-v1"

    print(f"Loading dataset from: {csv_path}")
    df = pd.read_csv(csv_path)
    if args.sample_size and len(df) > args.sample_size:
        df = df.sort_values("step").iloc[: args.sample_size].reset_index(drop=True)

    summary = train_pipeline(
        raw_df=df,
        artifacts_dir=settings.resolve_path(settings.ml_artifacts_dir),
        dataset_version=dataset_version,
        mlflow_tracking_uri=settings.mlflow_tracking_uri,
        seed=args.seed,
    )
    print("\n=== MODEL COMPARISON (HELD-OUT CHRONOLOGICAL TEST SPLIT) ===")
    for m in summary["models"]:
        mt = m["metrics"]
        marker = " [ACTIVE]" if m["version_tag"] == summary["active_version_tag"] else ""
        print(
            f"- {m['model_name']}{marker}: PR-AUC={mt['pr_auc']:.4f} | ROC-AUC={mt['roc_auc']:.4f} | "
            f"Prec={mt['precision']:.4f} | Rec={mt['recall']:.4f} | F1={mt['f1_score']:.4f} | "
            f"Thr={m['decision_threshold']:.3f} | Brier={mt['brier_score']:.5f} | Lat={mt['inference_latency_ms']:.3f}ms"
        )


if __name__ == "__main__":
    main()
