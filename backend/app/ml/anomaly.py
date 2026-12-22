"""Independent unsupervised anomaly detection engine using Isolation Forest.

Strictly separated from supervised fraud classification: an unusual transaction
is NOT automatically fraudulent.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from app.ml.features import ANOMALY_FEATURE_COLUMNS


class AnomalyDetector:
    """Isolation Forest wrapper producing normalized [0, 1] anomaly scores."""

    def __init__(self, contamination: float = 0.05, random_state: int = 42) -> None:
        self.contamination = contamination
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.model = IsolationForest(
            n_estimators=180,
            contamination=contamination,
            random_state=random_state,
            n_jobs=-1,
        )
        self.feature_columns = list(ANOMALY_FEATURE_COLUMNS)
        self.feature_means: dict[str, float] = {}
        self.feature_stds: dict[str, float] = {}
        self.raw_min: float = -0.25
        self.raw_max: float = 0.25
        self.is_fitted: bool = False

    def fit(self, x_train: pd.DataFrame) -> "AnomalyDetector":
        mat = x_train[self.feature_columns].replace([np.inf, -np.inf], 0.0).fillna(0.0)
        for col in self.feature_columns:
            self.feature_means[col] = float(mat[col].mean())
            self.feature_stds[col] = max(float(mat[col].std(ddof=0)), 1e-6)

        scaled = self.scaler.fit_transform(mat)
        self.model.fit(scaled)
        raw_scores = self.model.decision_function(scaled)
        # In IsolationForest, LOWER decision_function = MORE anomalous
        self.raw_min = float(np.percentile(raw_scores, 1))
        self.raw_max = float(np.percentile(raw_scores, 99))
        if self.raw_max - self.raw_min < 1e-6:
            self.raw_max = self.raw_min + 1.0
        self.is_fitted = True
        return self

    def score_dataframe(self, x_df: pd.DataFrame) -> list[dict]:
        if not self.is_fitted:
            raise RuntimeError("AnomalyDetector must be fitted before scoring.")
        mat = x_df[self.feature_columns].replace([np.inf, -np.inf], 0.0).fillna(0.0)
        scaled = self.scaler.transform(mat)
        raw_scores = self.model.decision_function(scaled)
        preds = self.model.predict(scaled)  # -1 = anomaly, 1 = normal

        # Map lower raw_score -> higher normalized anomaly score in [0, 1]
        norm_scores = np.clip((self.raw_max - raw_scores) / (self.raw_max - self.raw_min), 0.0, 1.0)

        results: list[dict] = []
        for idx in range(len(mat)):
            score = float(norm_scores[idx])
            raw = float(raw_scores[idx])
            is_anom = bool(preds[idx] == -1)
            if score >= 0.78:
                cls = "Highly Unusual"
            elif score >= 0.52 or is_anom:
                cls = "Unusual"
            else:
                cls = "Normal"

            # Identify top univariate deviations contributing to unusualness
            signals = []
            row = mat.iloc[idx]
            for col in self.feature_columns:
                val = float(row[col])
                z = abs((val - self.feature_means[col]) / self.feature_stds[col])
                if z >= 1.5:
                    signals.append(
                        {
                            "feature": col,
                            "value": round(val, 4),
                            "baseline_mean": round(self.feature_means[col], 4),
                            "abs_zscore": round(z, 2),
                            "direction": "high" if val > self.feature_means[col] else "low",
                        }
                    )
            signals.sort(key=lambda item: item["abs_zscore"], reverse=True)
            results.append(
                {
                    "detector_name": "isolation_forest",
                    "raw_decision_score": round(raw, 5),
                    "normalized_anomaly_score": round(score, 5),
                    "is_anomaly": is_anom,
                    "classification": cls,
                    "contributing_signals": signals[:5],
                    "note": "Unusual behavioral profile does not automatically indicate fraud.",
                }
            )
        return results
