"""Data preprocessing, schema validation, data quality auditing, and chronological splitting."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Tuple

import numpy as np
import pandas as pd

REQUIRED_PAYSIM_COLUMNS = [
    "step",
    "type",
    "amount",
    "nameOrig",
    "oldbalanceOrg",
    "newbalanceOrig",
    "nameDest",
    "oldbalanceDest",
    "newbalanceDest",
]

VALID_TX_TYPES = {"PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT"}


def validate_transaction_dataframe(df: pd.DataFrame) -> dict:
    """Validate incoming dataset against PaySim-compatible schema requirements."""
    missing_cols = [c for c in REQUIRED_PAYSIM_COLUMNS if c not in df.columns]
    warnings: list[str] = []
    errors: list[str] = []

    if df.empty:
        errors.append("Dataset contains zero rows.")
    if missing_cols:
        errors.append(f"Missing required columns: {', '.join(missing_cols)}")

    numeric_issues: dict[str, int] = {}
    if not missing_cols and not df.empty:
        for col in ["step", "amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]:
            coerced = pd.to_numeric(df[col], errors="coerce")
            bad = int(coerced.isna().sum())
            if bad > 0:
                numeric_issues[col] = bad
                warnings.append(f"Column '{col}' has {bad} missing or non-numeric values.")
        neg_amt = int((pd.to_numeric(df["amount"], errors="coerce") < 0).sum())
        if neg_amt > 0:
            warnings.append(f"{neg_amt} rows contain negative transaction amounts.")
        unknown_types = sorted(set(df["type"].dropna().astype(str).str.upper()) - VALID_TX_TYPES)
        if unknown_types:
            warnings.append(f"Unseen transaction types detected: {', '.join(unknown_types)}")

    has_labels = "isFraud" in df.columns and df["isFraud"].notna().any()
    if not has_labels:
        warnings.append("No ground-truth 'isFraud' labels present; supervised evaluation disabled for this file.")

    return {
        "is_valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "missing_columns": missing_cols,
        "numeric_issues": numeric_issues,
        "has_labels": bool(has_labels),
    }


def compute_data_quality_report(df: pd.DataFrame, dataset_version: str = "synthetic-v1") -> dict:
    """Compute real data quality, missingness, duplicate, outlier, and class distribution metrics."""
    validation = validate_transaction_dataframe(df)
    total_rows = int(len(df))
    if total_rows == 0:
        return {
            "dataset_version": dataset_version,
            "total_records": 0,
            "duplicate_records": 0,
            "missing_values": {},
            "class_distribution": {},
            "type_distribution": {},
            "feature_distributions": {},
            "outliers": {},
            "validation": validation,
        }

    # Missing counts per column
    missing_values = {
        col: int(cnt) for col, cnt in df.isna().sum().items() if int(cnt) > 0
    }

    # Duplicates
    key_cols = [c for c in ["step", "type", "amount", "nameOrig", "nameDest"] if c in df.columns]
    dup_exact = int(df.duplicated().sum())
    dup_keys = int(df.duplicated(subset=key_cols).sum()) if key_cols else dup_exact

    # Class distribution
    class_dist: dict[str, int] = {}
    fraud_rate = None
    if "isFraud" in df.columns:
        vc = df["isFraud"].fillna(-1).astype(int).value_counts().to_dict()
        class_dist = {
            ("fraud" if k == 1 else "legitimate" if k == 0 else "unlabeled"): int(v)
            for k, v in vc.items()
        }
        labeled = df["isFraud"].dropna()
        if len(labeled) > 0:
            fraud_rate = round(float(labeled.mean()), 5)

    # Type distribution
    type_dist: dict[str, int] = {}
    if "type" in df.columns:
        type_dist = {str(k): int(v) for k, v in df["type"].astype(str).value_counts().to_dict().items()}

    # Numeric feature summaries + IQR outlier counts
    feature_dists: dict[str, dict] = {}
    outliers: dict[str, int] = {}
    for col in ["amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]:
        if col in df.columns:
            s = pd.to_numeric(df[col], errors="coerce").dropna()
            if len(s) == 0:
                continue
            q1, q3 = float(s.quantile(0.25)), float(s.quantile(0.75))
            iqr = q3 - q1
            upper = q3 + 1.5 * iqr
            lower = q1 - 1.5 * iqr
            outliers[col] = int(((s < lower) | (s > upper)).sum())
            feature_dists[col] = {
                "mean": round(float(s.mean()), 2),
                "std": round(float(s.std(ddof=0)), 2),
                "min": round(float(s.min()), 2),
                "p25": round(q1, 2),
                "median": round(float(s.median()), 2),
                "p75": round(q3, 2),
                "p95": round(float(s.quantile(0.95)), 2),
                "max": round(float(s.max()), 2),
            }

    # Amount histogram bins (log-ish buckets for chart)
    amount_hist = []
    if "amount" in df.columns:
        edges = [0, 50, 200, 500, 1000, 5000, 15000, 50000, float("inf")]
        labels = ["$0-50", "$50-200", "$200-500", "$500-1k", "$1k-5k", "$5k-15k", "$15k-50k", "$50k+"]
        s_amt = pd.to_numeric(df["amount"], errors="coerce").dropna()
        cats = pd.cut(s_amt, bins=edges, labels=labels, include_lowest=True)
        vc_amt = cats.value_counts().reindex(labels, fill_value=0)
        amount_hist = [{"bucket": str(k), "count": int(v)} for k, v in vc_amt.items()]

    return {
        "dataset_version": dataset_version,
        "total_records": total_rows,
        "total_columns": int(df.shape[1]),
        "duplicate_records": dup_exact,
        "potential_key_duplicates": dup_keys,
        "missing_values": missing_values,
        "missing_ratio": round(float(df.isna().sum().sum()) / max(1, total_rows * max(1, df.shape[1])), 6),
        "fraud_rate": fraud_rate,
        "class_distribution": class_dist,
        "type_distribution": type_dist,
        "feature_distributions": feature_dists,
        "amount_histogram": amount_hist,
        "outliers": outliers,
        "validation": validation,
        "is_synthetic_enrichment_present": bool(
            "device_id" in df.columns or "ip_address" in df.columns
        ),
    }


def clean_transactions(df: pd.DataFrame) -> pd.DataFrame:
    """Clean, normalize types, fill safe defaults, and deduplicate exact rows."""
    cleaned = df.copy()
    validation = validate_transaction_dataframe(cleaned)
    if not validation["is_valid"]:
        raise ValueError("; ".join(validation["errors"]))

    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    cleaned["type"] = cleaned["type"].astype(str).str.strip().str.upper()

    for col in ["step", "amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce").fillna(0.0)
    cleaned["step"] = cleaned["step"].astype(int)
    cleaned["amount"] = cleaned["amount"].clip(lower=0.0)

    cleaned["nameOrig"] = cleaned["nameOrig"].astype(str).str.strip()
    cleaned["nameDest"] = cleaned["nameDest"].astype(str).str.strip()

    if "transaction_id" not in cleaned.columns:
        cleaned["transaction_id"] = [f"TXN-{200001 + i}" for i in range(len(cleaned))]

    if "timestamp" not in cleaned.columns:
        base_ts = datetime(2026, 10, 1, 0, 0, 0, tzinfo=timezone.utc)
        cleaned["timestamp"] = [
            (base_ts + timedelta(hours=int(s) - 1)).isoformat() for s in cleaned["step"]
        ]

    if "isFraud" in cleaned.columns:
        cleaned["isFraud"] = pd.to_numeric(cleaned["isFraud"], errors="coerce")
    else:
        cleaned["isFraud"] = np.nan

    if "isFlaggedFraud" not in cleaned.columns:
        cleaned["isFlaggedFraud"] = 0

    for opt_col in ["location", "device_id", "ip_address", "merchant_category", "fraud_pattern"]:
        if opt_col not in cleaned.columns:
            cleaned[opt_col] = None

    if "is_synthetic_enrichment" not in cleaned.columns:
        cleaned["is_synthetic_enrichment"] = bool(
            cleaned["device_id"].notna().any() or cleaned["ip_address"].notna().any()
        )

    # Sort chronologically for leak-free splitting & historical features
    ts_sort = pd.to_datetime(cleaned["timestamp"], utc=True, errors="coerce")
    cleaned["_ts_sort"] = ts_sort
    cleaned = cleaned.sort_values(["step", "_ts_sort", "transaction_id"]).drop(columns=["_ts_sort"]).reset_index(drop=True)
    return cleaned


def chronological_split(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Chronologically split sorted transactions into train / validation / test sets."""
    n = len(df)
    if n < 10:
        raise ValueError("Need at least 10 transactions for chronological train/val/test splitting.")
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    train_df = df.iloc[:train_end].copy().reset_index(drop=True)
    val_df = df.iloc[train_end:val_end].copy().reset_index(drop=True)
    test_df = df.iloc[val_end:].copy().reset_index(drop=True)

    train_df["dataset_split"] = "train"
    val_df["dataset_split"] = "val"
    test_df["dataset_split"] = "test"
    return train_df, val_df, test_df
