---
doc_id: MET-003
title: Risk Classification and Scoring Methodology
doc_type: methodology
category: scoring
risk_level: all
source: FinGuard AI Educational Knowledge Base (Synthetic Example)
version: 1.0.0
---

> **Educational Notice**: Documents the transparent heuristic risk aggregation design of FinGuard AI. This score is an illustrative composite triage index, NOT a statistically calibrated probability of fraud.

# Risk Classification and Scoring Methodology

## 1. Separation of Signals
FinGuard AI intentionally maintains four distinct signal families so analysts can inspect each source independently:
1. **Supervised ML Fraud Probability (`ml_probability`)**: Produced by the best validated classifier (e.g., XGBoost, Random Forest, or Logistic Regression) calibrated on a held-out chronological validation split using Platt/sigmoid or isotonic calibration.
2. **Unsupervised Anomaly Score (`anomaly_score`)**: Produced independently by an Isolation Forest fitted on historical training features without fraud labels. Normalized to `[0, 1]` where higher values denote more unusual behavior.
3. **Behavioral Deviation Index (`behavioral_score`)**: Deterministic rule-based summary reflecting account amount ratio, velocity burst, off-hours activity, and balance drain ratio.
4. **Graph Relationship Indicator (`graph_score`)**: NetworkX-derived indicator measuring high-centrality hub proximity, shared-entity count, and connected-component risk density.

## 2. Composite Triage Score
By default, FinGuard AI combines normalized signals using **configurable transparent weights**:
- ML Probability: `0.50`
- Anomaly Score: `0.20`
- Behavioral Index: `0.15`
- Graph Indicator: `0.15`

Weights are exposed via environment variables and configuration files so reviewers can evaluate sensitivity. **If a signal is unavailable**, its weight is redistributed proportionally among available signals and an explicit `missing_signals` warning plus elevated uncertainty band is attached to the assessment.

## 3. Why Composite Score != Probability
Because the behavioral and graph components are heuristic indices rather than jointly calibrated likelihood estimators, the composite score is strictly a **prioritization ranking score** (`0.00 – 1.00`), never a literal fraud probability. Use the standalone `ml_probability` (with its evaluated Brier score and reliability curve) when referencing probabilistic likelihood.

## 4. Uncertainty Reporting
Uncertainty rises when:
- Signals disagree strongly (e.g., high ML score but low anomaly score, or high graph score with low ML score).
- Account history length is fewer than 3 prior transactions (cold-start uncertainty).
- One or more enrichment tools fail or return empty context.
- Current transaction features fall outside the training distribution (drift).
