"""CLI script to generate the reproducible synthetic PaySim-compatible dataset."""

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "backend"))

from app.ml.data_generator import save_synthetic_dataset  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Generate FinGuard AI synthetic mobile money dataset.")
    parser.add_argument("--rows", type=int, default=12000, help="Number of transactions to generate.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--output",
        type=str,
        default=str(REPO_ROOT / "data" / "sample" / "synthetic_paysim_sample.csv"),
    )
    args = parser.parse_args()

    out_path, meta = save_synthetic_dataset(Path(args.output), n_transactions=args.rows, seed=args.seed)
    meta_path = out_path.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Generated synthetic dataset: {json.dumps(meta, indent=2)}")


if __name__ == "__main__":
    main()
