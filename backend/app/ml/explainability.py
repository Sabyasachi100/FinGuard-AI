"""Explainable AI module using SHAP with documented fallback attribution.

Distinguishes statistical model attributions from causal explanations.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger("finguard.explainability")


class ModelExplainer:
    """Computes global feature importance and local SHAP attributions."""

    def __init__(self, base_estimator: Any, feature_names: list[str], background_df: pd.DataFrame) -> None:
        self.base_estimator = base_estimator
        self.feature_names = list(feature_names)
        self.method = "unavailable"
        self.explainer: Any = None
        self.background_means = background_df[self.feature_names].mean().to_numpy(dtype=float)
        self._init_explainer(background_df)

    def _unwrap_estimator(self, est: Any) -> Any:
        # Handle CalibratedClassifierCV wrapping or sklearn Pipeline
        if hasattr(est, "calibrated_classifiers_") and est.calibrated_classifiers_:
            cc = est.calibrated_classifiers_[0]
            inner = getattr(cc, "estimator", None) or getattr(cc, "base_estimator", None)
            if inner is not None:
                return inner
        return est

    def _init_explainer(self, background_df: pd.DataFrame) -> None:
        target = self._unwrap_estimator(self.base_estimator)
        bg = background_df[self.feature_names].replace([np.inf, -np.inf], 0.0).fillna(0.0)
        bg_sample = bg.sample(n=min(120, len(bg)), random_state=42)

        try:
            import shap

            # Prefer TreeExplainer for tree ensembles
            name = type(target).__name__.lower()
            if any(k in name for k in ("xgb", "forest", "tree", "gradientboosting")):
                self.explainer = shap.TreeExplainer(target)
                self.method = "shap_tree"
                return

            # LinearExplainer for linear pipelines
            if hasattr(target, "named_steps") and "clf" in target.named_steps:
                clf = target.named_steps["clf"]
                if "scaler" in target.named_steps:
                    bg_scaled = target.named_steps["scaler"].transform(bg_sample)
                else:
                    bg_scaled = bg_sample.to_numpy()
                if hasattr(clf, "coef_"):
                    self.explainer = shap.LinearExplainer(clf, bg_scaled)
                    self.method = "shap_linear"
                    return
        except Exception as exc:
            logger.warning("SHAP initialization failed (%s); using permutation/coef fallback.", exc)

        # Fallback: linear coefficients or mean-deviation proxy (clearly labeled!)
        self.method = "model_attribution_fallback"

    def _extract_shap_matrix(self, x_df: pd.DataFrame) -> tuple[np.ndarray, float]:
        mat = x_df[self.feature_names].replace([np.inf, -np.inf], 0.0).fillna(0.0)
        target = self._unwrap_estimator(self.base_estimator)

        if self.method == "shap_tree" and self.explainer is not None:
            raw = self.explainer.shap_values(mat)
            if isinstance(raw, list):
                vals = np.asarray(raw[1] if len(raw) > 1 else raw[0], dtype=float)
                ev = self.explainer.expected_value
                base = float(ev[1] if isinstance(ev, (list, np.ndarray)) and len(ev) > 1 else np.ravel(ev)[0])
            else:
                arr = np.asarray(raw, dtype=float)
                if arr.ndim == 3:
                    vals = arr[:, :, 1]
                    ev = self.explainer.expected_value
                    base = float(np.ravel(ev)[1] if len(np.ravel(ev)) > 1 else np.ravel(ev)[0])
                else:
                    vals = arr
                    base = float(np.ravel(self.explainer.expected_value)[0])
            return vals, base

        if self.method == "shap_linear" and self.explainer is not None:
            if hasattr(target, "named_steps") and "scaler" in target.named_steps:
                scaled = target.named_steps["scaler"].transform(mat)
            else:
                scaled = mat.to_numpy()
            vals = np.asarray(self.explainer.shap_values(scaled), dtype=float)
            base = float(np.ravel(self.explainer.expected_value)[0])
            return vals, base

        # Fallback attribution
        vals = np.zeros((len(mat), len(self.feature_names)), dtype=float)
        base = 0.0
        if hasattr(target, "named_steps") and "clf" in target.named_steps and hasattr(target.named_steps["clf"], "coef_"):
            scaler = target.named_steps.get("scaler")
            scaled = scaler.transform(mat) if scaler is not None else mat.to_numpy()
            coefs = np.ravel(target.named_steps["clf"].coef_)
            vals = scaled * coefs
        elif hasattr(target, "feature_importances_"):
            imps = np.asarray(target.feature_importances_, dtype=float)
            stds = np.maximum(mat.std(axis=0).to_numpy(dtype=float), 1e-6)
            vals = ((mat.to_numpy(dtype=float) - self.background_means) / stds) * imps
        return vals, base

    def explain_local(self, x_row: pd.DataFrame, top_k: int = 8) -> dict:
        try:
            vals, base = self._extract_shap_matrix(x_row.iloc[:1])
            row_vals = vals[0]
            feat_vals = x_row.iloc[0][self.feature_names].to_numpy(dtype=float)
            items = []
            for name, contrib, fval in zip(self.feature_names, row_vals, feat_vals):
                items.append(
                    {
                        "feature": name,
                        "value": round(float(fval), 4),
                        "contribution": round(float(contrib), 5),
                        "direction": "increases_risk" if contrib >= 0 else "reduces_risk",
                    }
                )
            items.sort(key=lambda d: abs(d["contribution"]), reverse=True)
            return {
                "method": self.method,
                "base_value": round(base, 5),
                "top_contributions": items[:top_k],
                "disclaimer": (
                    "Feature attributions measure statistical model contribution relative to "
                    "the baseline; they indicate correlation, not causal fraud intent."
                ),
            }
        except Exception as exc:
            logger.warning("Local explanation failed: %s", exc)
            return {
                "method": "unavailable",
                "base_value": 0.0,
                "top_contributions": [],
                "disclaimer": f"Model explanation temporarily unavailable: {exc}",
            }

    def explain_global(self, sample_df: pd.DataFrame, top_k: int = 15) -> dict:
        try:
            sub = sample_df.sample(n=min(300, len(sample_df)), random_state=42)
            vals, base = self._extract_shap_matrix(sub)
            mean_abs = np.mean(np.abs(vals), axis=0)
            mean_signed = np.mean(vals, axis=0)
            order = np.argsort(mean_abs)[::-1][:top_k]

            importance = [
                {
                    "feature": self.feature_names[i],
                    "mean_abs_shap": round(float(mean_abs[i]), 5),
                    "mean_signed_shap": round(float(mean_signed[i]), 5),
                }
                for i in order
            ]
            # Summary scatter samples for top 8 features
            summary_points = []
            for i in order[:8]:
                col_vals = sub[self.feature_names[i]].to_numpy(dtype=float)
                cmin, cmax = float(col_vals.min()), float(col_vals.max())
                span = max(cmax - cmin, 1e-6)
                idx_pick = np.linspace(0, len(sub) - 1, min(35, len(sub)), dtype=int)
                for j in idx_pick:
                    summary_points.append(
                        {
                            "feature": self.feature_names[i],
                            "shap_value": round(float(vals[j, i]), 5),
                            "norm_feature_value": round(float((col_vals[j] - cmin) / span), 3),
                        }
                    )
            return {
                "method": self.method,
                "base_value": round(base, 5),
                "feature_importance": importance,
                "summary_points": summary_points,
            }
        except Exception as exc:
            logger.warning("Global explanation failed: %s", exc)
            return {
                "method": "unavailable",
                "base_value": 0.0,
                "feature_importance": [],
                "summary_points": [],
            }
