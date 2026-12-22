"""Data drift and prediction distribution monitoring (PSI + KS statistic)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Compute Population Stability Index between reference and current arrays."""
    exp = np.asarray(expected, dtype=float)
    act = np.asarray(actual, dtype=float)
    exp = exp[np.isfinite(exp)]
    act = act[np.isfinite(act)]
    if len(exp) < 5 or len(act) < 5:
        return 0.0

    quantiles = np.linspace(0, 1, bins + 1)
    edges = np.unique(np.quantile(exp, quantiles))
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    exp_counts, _ = np.histogram(exp, bins=edges)
    act_counts, _ = np.histogram(act, bins=edges)

    eps = 1e-4
    exp_pct = np.clip(exp_counts / max(1, exp_counts.sum()), eps, 1.0)
    act_pct = np.clip(act_counts / max(1, act_counts.sum()), eps, 1.0)

    psi = float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))
    return round(max(0.0, psi), 5)


def psi_status(psi_value: float) -> str:
    if psi_value >= 0.25:
        return "significant_drift"
    if psi_value >= 0.10:
        return "moderate_shift"
    return "stable"


def build_reference_profile(
    x_train: pd.DataFrame,
    train_probs: np.ndarray,
    monitored_features: list[str],
) -> dict:
    """Capture compact reference distribution quantiles for drift monitoring."""
    feats: dict[str, dict] = {}
    for col in monitored_features:
        if col not in x_train.columns:
            continue
        vals = x_train[col].replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=float)
        if len(vals) == 0:
            continue
        sample = np.quantile(vals, np.linspace(0, 1, 200)) if len(vals) > 200 else vals
        feats[col] = {
            "mean": round(float(vals.mean()), 4),
            "std": round(float(vals.std(ddof=0)), 4),
            "sample": [round(float(v), 4) for v in sample],
        }
    p_vals = np.asarray(train_probs, dtype=float)
    p_sample = np.quantile(p_vals, np.linspace(0, 1, 200)) if len(p_vals) > 200 else p_vals
    return {
        "features": feats,
        "prediction_probs": {
            "mean": round(float(p_vals.mean()), 5),
            "sample": [round(float(v), 5) for v in p_sample],
        },
        "reference_count": int(len(x_train)),
    }


def compute_drift_report(
    reference_profile: dict,
    current_df: pd.DataFrame,
    current_probs: np.ndarray | None = None,
) -> dict:
    """Compare current feature & prediction distributions against training reference."""
    feature_results = []
    for col, ref in reference_profile.get("features", {}).items():
        if col not in current_df.columns:
            continue
        cur_vals = current_df[col].replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=float)
        ref_vals = np.asarray(ref["sample"], dtype=float)
        if len(cur_vals) < 5:
            continue
        psi_val = compute_psi(ref_vals, cur_vals)
        ks_stat, ks_p = ks_2samp(ref_vals, cur_vals)
        feature_results.append(
            {
                "feature": col,
                "psi": psi_val,
                "status": psi_status(psi_val),
                "ks_statistic": round(float(ks_stat), 4),
                "ks_pvalue": round(float(ks_p), 5),
                "ref_mean": ref["mean"],
                "cur_mean": round(float(cur_vals.mean()), 4),
            }
        )
    feature_results.sort(key=lambda r: r["psi"], reverse=True)

    pred_drift = None
    if current_probs is not None and "prediction_probs" in reference_profile:
        ref_p = np.asarray(reference_profile["prediction_probs"]["sample"], dtype=float)
        cur_p = np.asarray(current_probs, dtype=float)
        p_psi = compute_psi(ref_p, cur_p)
        pred_drift = {
            "psi": p_psi,
            "status": psi_status(p_psi),
            "ref_mean_prob": reference_profile["prediction_probs"]["mean"],
            "cur_mean_prob": round(float(cur_p.mean()), 5) if len(cur_p) else 0.0,
        }

    overall = "stable"
    if any(r["status"] == "significant_drift" for r in feature_results):
        overall = "significant_drift"
    elif any(r["status"] == "moderate_shift" for r in feature_results):
        overall = "moderate_shift"

    return {
        "overall_status": overall,
        "reference_count": reference_profile.get("reference_count", 0),
        "current_count": int(len(current_df)),
        "feature_drift": feature_results,
        "prediction_drift": pred_drift,
        "caveat": (
            "Distribution shifts (PSI / KS) do not by themselves prove model accuracy "
            "degradation; ground-truth labels are required to verify performance impact."
        ),
    }
