---
doc_id: GOV-004
title: Responsible AI Governance & Model Limitations
doc_type: governance
category: compliance
risk_level: all
source: FinGuard AI Educational Knowledge Base (Synthetic Example)
version: 1.0.0
---

> **Educational Notice**: Framework guiding ethical experimentation inside the FinGuard AI research prototype.

# Responsible AI Governance & Model Limitations

## 1. Non-Discrimination & Protected Attributes
FinGuard AI excludes protected personal attributes (race, gender, age, religion, nationality, ethnicity, disability, marital status) from model training, feature engineering, anomaly scoring, and risk aggregation. Investigations must rely solely on transactional, behavioral, and structural network signals.

## 2. Explainability vs Causality
SHAP feature attributions and global importance plots quantify **statistical associations** learned by a model from historical training data. A positive SHAP value indicates the feature pushed the model's prediction upward relative to the baseline; it does **not** prove causal fraud intent.

## 3. Human Accountability
AI agents, classifiers, and RAG retrieval pipelines function strictly as decision-support tooling. No autonomous component is permitted to suspend accounts, block transactions, file regulatory reports, or impose financial penalties.

## 4. Synthetic Data Limitations
- Simulated transaction logs cannot capture the full adversarial adaptation, macro-economic seasonality, or social engineering nuances of live payment networks.
- Evaluation metrics (PR-AUC, precision, recall, ROC-AUC) obtained on synthetic data measure pipeline validity and comparative model quality—they must **never** be represented as expected real-world fraud catch rates.
- Simulated `device_id`, `ip_address`, and `location` fields exist solely for demonstrating NetworkX graph exploration and are clearly marked as synthetic demonstration metadata.

## 5. False Positive Harm Awareness
Aggressive thresholds increase recall at the cost of false positives. Excessive false positives cause customer friction, delayed legitimate transfers, and analyst alert fatigue. Analysts should regularly inspect the **Model Performance Center** threshold trade-off curves and monitor false positive disposition rates.

## 6. Transparency in Offline / Mock LLM Mode
When no external LLM API credential (`GEMINI_API_KEY`) is configured, FinGuard AI runs a deterministic offline synthesis engine (`llm_mode: deterministic_offline`) grounded directly in tool outputs. All reports and chat responses visibly disclose the active execution mode.
