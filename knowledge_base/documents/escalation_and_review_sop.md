---
doc_id: SOP-005
title: Escalation and Human Review Standard Operating Procedure
doc_type: sop
category: review
risk_level: medium
source: FinGuard AI Educational Knowledge Base (Synthetic Example)
version: 1.0.0
---

> **Educational Notice**: Synthetic operational procedure designed to demonstrate structured policy retrieval (RAG) in an AI investigation workspace.

# Escalation and Human Review SOP

## 1. Criteria Suggesting Escalation (Human Judgment Required)
Consider marking an investigation `Escalated` when **two or more independent evidence families** corroborate elevated risk:
- Supervised ML fraud probability exceeds the active operating threshold AND top SHAP features reflect genuine behavioral/velocity risk (not merely missing counterparty data).
- Account displays a balance drain ratio above 0.85 combined with a rapid subsequent `CASH_OUT` or multi-hop chain.
- Graph analysis reveals a dense connected component containing previously confirmed/escalated high-risk accounts.
- Historical comparison shows a >5x deviation from established account spending patterns without a benign recurring explanation.

## 2. Criteria Suggesting False Positive Resolution
Consider marking an investigation `False Positive` when:
- Only one weak signal triggered (e.g., isolated high anomaly score due to a single large payment to a well-established merchant).
- Shared device or IP linkage involves high-degree public/shared infrastructure with no corroborating suspicious transfer behavior.
- Transaction aligns with historical periodic activity (e.g., recurring monthly payment amount and cadence).

## 3. Required Documentation for Escalated Cases
Before changing status to `Escalated`, the analyst review note should summarize:
1. Primary transaction ID and involved accounts/merchants.
2. Summary of corroborating evidence across ML, anomaly, behavioral, and graph modules.
3. Contradictory or mitigating factors identified.
4. Explicit data gaps or uncertainty notes.
5. Recommended non-automated next investigative steps (e.g., verify counterparty onboarding history, request step-up authentication review in a real workflow).
