"""Transparent configurable risk aggregation engine.

Combines 4 independent signal families into a heuristic triage index [0, 1].
EXPLICITLY NOT a calibrated probability of fraud.
"""

from __future__ import annotations

from app.core.config import get_settings


def compute_composite_risk(
    ml_probability: float | None,
    anomaly_score: float | None,
    behavioral_score: float | None,
    graph_score: float | None,
    prior_tx_count: int = 0,
) -> dict:
    """Aggregate available evidence signals with full weight transparency & uncertainty flags."""
    settings = get_settings()
    base_weights = settings.normalized_risk_weights

    available = {
        "ml": ml_probability,
        "anomaly": anomaly_score,
        "behavioral": behavioral_score,
        "graph": graph_score,
    }
    missing_signals = [k for k, v in available.items() if v is None]
    present_weight_sum = sum(base_weights[k] for k, v in available.items() if v is not None)

    effective_weights: dict[str, float] = {}
    weighted_components: dict[str, float] = {}
    composite = 0.0

    if present_weight_sum > 0:
        for k, v in available.items():
            if v is not None:
                ew = base_weights[k] / present_weight_sum
                val = max(0.0, min(1.0, float(v)))
                effective_weights[k] = round(ew, 4)
                weighted_components[k] = round(ew * val, 4)
                composite += ew * val
            else:
                effective_weights[k] = 0.0
                weighted_components[k] = 0.0

    composite = round(max(0.0, min(1.0, composite)), 4)

    if composite >= settings.risk_threshold_high:
        category = "HIGH"
    elif composite >= settings.risk_threshold_medium:
        category = "MEDIUM"
    else:
        category = "LOW"

    # Uncertainty estimation based on missing signals, signal disagreement, and cold-start history
    present_vals = [float(v) for v in available.values() if v is not None]
    spread = (max(present_vals) - min(present_vals)) if len(present_vals) >= 2 else 0.0
    uncertainty_reasons = []
    if missing_signals:
        uncertainty_reasons.append(f"Missing signal(s): {', '.join(missing_signals)}.")
    if spread >= 0.55:
        uncertainty_reasons.append(
            f"High cross-signal disagreement (spread {spread:.2f} between highest and lowest evidence score)."
        )
    if prior_tx_count < 3:
        uncertainty_reasons.append(
            f"Cold-start account history ({prior_tx_count} prior transactions observed)."
        )

    if len(missing_signals) >= 2 or (spread >= 0.65 and prior_tx_count < 2):
        uncertainty_level = "HIGH"
    elif uncertainty_reasons:
        uncertainty_level = "MEDIUM"
    else:
        uncertainty_level = "LOW"

    return {
        "composite_risk_score": composite,
        "risk_category": category,
        "is_calibrated_probability": False,
        "methodology_note": (
            "Heuristic weighted triage score combining independent ML, anomaly, behavioral, "
            "and graph indicators. Use standalone ml_probability for calibrated model likelihood."
        ),
        "configured_weights": base_weights,
        "effective_weights": effective_weights,
        "raw_signals": {k: (round(float(v), 4) if v is not None else None) for k, v in available.items()},
        "weighted_contributions": weighted_components,
        "thresholds": {
            "medium": settings.risk_threshold_medium,
            "high": settings.risk_threshold_high,
        },
        "missing_signals": missing_signals,
        "signal_spread": round(spread, 4),
        "uncertainty_level": uncertainty_level,
        "uncertainty_reasons": uncertainty_reasons,
    }
