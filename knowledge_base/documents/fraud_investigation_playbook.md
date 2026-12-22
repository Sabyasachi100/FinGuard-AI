---
doc_id: POL-001
title: Synthetic Fraud Investigation Playbook
doc_type: playbook
category: investigation
risk_level: all
source: FinGuard AI Educational Knowledge Base (Synthetic Example)
version: 1.0.0
---

> **Educational Notice**: This document is a synthetic educational example created for the FinGuard AI research prototype. It is NOT an official regulatory directive, bank policy, or PayPal document.

# Synthetic Fraud Investigation Playbook

## 1. Core Triage Principles
All automated risk alerts produced by FinGuard AI require **human-in-the-loop review** before any adverse account decision is considered. Automated models assist analysts by prioritizing cases and aggregating verifiable evidence; they never execute automatic account freezes, fund holds, or reversals.

## 2. Severity Tiering and Initial SLA Targets (Illustrative)
- **Low Risk (Composite Score < 0.35)**: Retain in automated monitoring logs. No immediate analyst intervention required unless correlated with an active escalated cluster or customer complaint.
- **Medium Risk (Composite Score 0.35 – 0.69)**: Place in standard analyst review queue. Inspect recent 7-day transaction history, check balance error anomalies, and confirm whether behavioral deviations match seasonal or recurring merchant patterns.
- **High Risk (Composite Score >= 0.70)**: Priority investigation queue. Trigger full multi-agent evidence dossier (ML attribution, anomaly assessment, behavioral timeline, graph neighborhood, and policy citations). Analyst must document supporting AND contradictory evidence before choosing `Escalated`, `Resolved`, or `False Positive`.

## 3. Evidence Verification Checklist
1. **Transaction Mechanics**: Inspect `type` (`TRANSFER`, `CASH_OUT`, `PAYMENT`, `DEBIT`, `CASH_IN`), amount, and origin/destination balance reconciliation (`oldbalanceOrg - amount` vs `newbalanceOrig`).
2. **Temporal & Velocity Signals**: Evaluate time elapsed since the originating account's previous transaction, hourly concentration, and burst frequency over rolling 1-hour and 24-hour windows.
3. **Counterparty Context**: Determine whether the destination account or merchant is new to the originator, dormant prior to the transfer, or acting as a high-centrality hub.
4. **Anomaly vs Fraud Separation**: Verify whether an elevated Isolation Forest anomaly score reflects an unusual legitimate event (e.g., high-value purchase, payroll disbursement) rather than deceptive behavior.
5. **Graph Context**: Treat shared device or IP links strictly as investigative leads requiring corroboration—household members, corporate offices, and public Wi-Fi naturally share network identifiers.

## 4. Handling Incomplete or Conflicting Evidence
When any investigative signal is missing (e.g., insufficient account history, unavailable graph enrichment, or tool timeout), analysts must explicitly record the uncertainty gap. Do not extrapolate missing attributes or assume guilt from absent records.

## 5. Disposition Definitions
- **Pending**: Automated alert generated; awaiting analyst assignment.
- **Under Review**: Actively being assessed by an analyst.
- **Escalated**: Sufficient corroborated indicators warrant secondary compliance/fraud lead review (human decision).
- **Resolved**: Investigation completed with documented conclusion.
- **False Positive**: Alert determined to represent legitimate activity; log for threshold tuning and drift monitoring.
