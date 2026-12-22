"""Modular, individually testable specialist agents for FinGuard AI.

Each agent:
  - Calls ONLY deterministic backend tools (ML bundle, Isolation Forest, SHAP,
    SQLAlchemy history, NetworkX graph, ChromaDB RAG).
  - Validates its output against a strict Pydantic schema.
  - Reports unavailable tools honestly without fabricating evidence.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from sqlalchemy.orm import Session

from app.agents.llm_provider import BaseLLMProvider, get_llm_provider
from app.agents.schemas import (
    BehavioralAnalysisOutput,
    FraudAnalysisOutput,
    GraphInvestigationOutput,
    InvestigationReportOutput,
    PolicyCitationItem,
    PolicyResearchOutput,
)
from app.agents.tools import (
    analyze_transaction_history,
    explore_transaction_graph,
    predict_fraud_tool,
    retrieve_investigation_policy,
)

logger = logging.getLogger("finguard.specialists")
_TXN_PATTERN = re.compile(r"\bTXN-\d+\b", re.IGNORECASE)


class FraudAnalysisAgent:
    """Evaluates ML fraud probability, Isolation Forest anomaly score, and SHAP attributions."""

    name = "FraudAnalysisAgent"

    def run(self, transaction: dict[str, Any]) -> FraudAnalysisOutput:
        tid = str(transaction.get("transaction_id", "UNKNOWN"))
        raw = predict_fraud_tool(transaction, include_explanation=True)
        if not raw.get("available"):
            return FraudAnalysisOutput(
                available=False,
                transaction_id=tid,
                error=str(raw.get("error") or "Prediction service unavailable."),
            )
        return FraudAnalysisOutput(
            available=True,
            transaction_id=tid,
            fraud_probability=raw.get("fraud_probability"),
            predicted_class=raw.get("predicted_class"),
            decision_threshold=raw.get("decision_threshold"),
            risk_category=str(raw.get("risk_category", "LOW")),
            model_name=raw.get("model_name"),
            model_version=raw.get("model_version"),
            is_calibrated=bool(raw.get("is_calibrated", False)),
            anomaly=raw.get("anomaly"),
            explanation=raw.get("explanation"),
        )


class BehavioralAnalysisAgent:
    """Analyzes historical account activity, spending deviations, drain ratios, and velocity."""

    name = "BehavioralAnalysisAgent"

    def run(self, db: Session, transaction: dict[str, Any]) -> BehavioralAnalysisOutput:
        raw = analyze_transaction_history(db, transaction)
        if not raw.get("available"):
            return BehavioralAnalysisOutput(
                available=False,
                account_id=transaction.get("origin_account_id"),
                error=str(raw.get("error") or "Behavioral history unavailable."),
            )
        return BehavioralAnalysisOutput(
            available=True,
            account_id=raw.get("account_id"),
            prior_tx_count=int(raw.get("prior_tx_count", 0)),
            avg_amount=float(raw.get("avg_amount", 0.0)),
            max_amount=float(raw.get("max_amount", 0.0)),
            amount_ratio_to_avg=float(raw.get("amount_ratio_to_avg", 1.0)),
            balance_drain_ratio=float(raw.get("balance_drain_ratio", 0.0)),
            balance_reconciliation_error=float(raw.get("balance_reconciliation_error", 0.0)),
            velocity_1h=int(raw.get("velocity_1h", 0)),
            velocity_24h=int(raw.get("velocity_24h", 0)),
            time_since_prev_hours=raw.get("time_since_prev_hours"),
            behavioral_score=raw.get("behavioral_score"),
            flags=[str(f) for f in raw.get("flags", [])],
            recent_transactions=list(raw.get("recent_transactions", [])),
        )


class GraphInvestigationAgent:
    """Queries the NetworkX heterogeneous relationship graph around a transaction."""

    name = "GraphInvestigationAgent"

    def run(self, transaction_id: str, max_hops: int = 2) -> GraphInvestigationOutput:
        raw = explore_transaction_graph(transaction_id, max_hops=max_hops)
        return GraphInvestigationOutput(
            found=bool(raw.get("found", False)),
            skipped=False,
            transaction_id=transaction_id,
            max_hops=int(raw.get("max_hops", max_hops)),
            graph_risk_score=raw.get("graph_risk_score"),
            findings=[str(f) for f in raw.get("findings", [])],
            metrics=dict(raw.get("metrics") or {}),
            shared_entities=dict(raw.get("shared_entities") or {}),
            pass_through_paths=list(raw.get("pass_through_paths") or []),
            related_high_risk_accounts=[str(a) for a in raw.get("related_high_risk_accounts") or []],
            nodes=list(raw.get("nodes") or []),
            edges=list(raw.get("edges") or []),
            caveat=str(raw.get("caveat") or "Graph proximity is never standalone proof of fraud."),
        )


class PolicyResearchAgent:
    """Retrieves relevant educational investigation guidelines & citations from ChromaDB RAG."""

    name = "PolicyResearchAgent"

    def build_query(
        self,
        transaction: dict[str, Any],
        fraud_analysis: dict[str, Any] | None = None,
    ) -> str:
        tx_type = transaction.get("tx_type", "TRANSFER")
        prob = (fraud_analysis or {}).get("fraud_probability") or 0.0
        parts = [f"{tx_type} transaction investigation escalation playbook"]
        if prob >= 0.65:
            parts.append("account takeover drain mule chain layering high risk")
        elif prob >= 0.30:
            parts.append("medium risk review balance discrepancy false positive")
        else:
            parts.append("low risk monitoring triage guidelines")
        parts.append("SHAP graph shared device IP responsible AI")
        return " ".join(parts)

    def run(
        self,
        transaction: dict[str, Any],
        fraud_analysis: dict[str, Any] | None = None,
        top_k: int = 4,
    ) -> PolicyResearchOutput:
        query = self.build_query(transaction, fraud_analysis)
        raw = retrieve_investigation_policy(query=query, top_k=top_k)
        items = [PolicyCitationItem.model_validate(r) for r in (raw.get("results") or [])]
        return PolicyResearchOutput(
            query=query,
            backend_mode=str(raw.get("backend_mode", "unknown")),
            has_relevant_context=bool(raw.get("has_relevant_context", False)),
            results=items,
            note=str(raw.get("note", "")),
        )


class InvestigationReportAgent:
    """Synthesizes verified multi-agent evidence into a structured, grounded report."""

    name = "InvestigationReportAgent"

    def __init__(self, llm_provider: BaseLLMProvider | None = None) -> None:
        self._llm = llm_provider

    def _audit_grounding(
        self,
        report: InvestigationReportOutput,
        allowed_tx_ids: set[str],
    ) -> list[str]:
        """Flag any TXN-* identifier emitted by an LLM that was absent from verified tool outputs."""
        warnings: list[str] = []
        blob = " ".join(
            [report.summary, *report.supporting_evidence, *report.contradictory_evidence]
        )
        cited = {m.upper() for m in _TXN_PATTERN.findall(blob)}
        invented = sorted(cited - allowed_tx_ids)
        if invented:
            warnings.append(
                f"Removed/flagged unverified transaction reference(s) absent from tool evidence: {', '.join(invented)}"
            )
            logger.warning("Grounding guard caught unverified TXN refs: %s", invented)
        return warnings

    def run(self, evidence_bundle: dict[str, Any]) -> InvestigationReportOutput:
        provider = self._llm or get_llm_provider()
        raw = provider.generate_investigation_narrative(evidence_bundle)
        report = InvestigationReportOutput.model_validate(raw)

        # Collect strictly verified TXN IDs present in input tool evidence
        allowed_ids: set[str] = set()
        tx = evidence_bundle.get("transaction") or {}
        if tx.get("transaction_id"):
            allowed_ids.add(str(tx["transaction_id"]).upper())
        for hist_tx in (evidence_bundle.get("behavioral_analysis") or {}).get("recent_transactions") or []:
            if hist_tx.get("transaction_id"):
                allowed_ids.add(str(hist_tx["transaction_id"]).upper())
        for p in (evidence_bundle.get("graph_analysis") or {}).get("pass_through_paths") or []:
            if p.get("followup_tx_id"):
                allowed_ids.add(str(p["followup_tx_id"]).upper())

        warnings = self._audit_grounding(report, allowed_ids)
        if warnings:
            report.grounding_warnings = warnings
        return report
