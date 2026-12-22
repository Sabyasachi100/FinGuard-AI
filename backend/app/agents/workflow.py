"""Stateful Multi-Agent Fraud Investigation Workflow built with LangGraph.

Workflow topology:
  START
    -> Transaction Validation
       ├── [invalid] -> END
       └── [valid]   -> Fraud Analysis Agent (ML + Anomaly + SHAP)
                           ├── [elevated / anomalous / force_deep] -> PARALLEL FAN-OUT:
                           │      ├── Behavioral Analysis Agent
                           │      ├── Graph Investigation Agent
                           │      └── Policy Research Agent (ChromaDB RAG)
                           └── [low-risk fast triage] ->
                                  ├── Behavioral Analysis Agent
                                  ├── Skip Graph (logged explicitly)
                                  └── Policy Research Agent
                           -> Evidence Aggregation (Transparent Risk Scoring)
                           -> Investigation Report Agent (Gemini API / Deterministic Offline + Grounding Guard)
                           -> Human Review Gate (always Pending — zero auto-actions)
                           -> END
"""

from __future__ import annotations

import logging
import operator
import time
import uuid
from datetime import datetime, timezone
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph
from sqlalchemy.orm import Session

from app.agents.schemas import AgentTraceEntry, GraphInvestigationOutput
from app.agents.specialists import (
    BehavioralAnalysisAgent,
    FraudAnalysisAgent,
    GraphInvestigationAgent,
    InvestigationReportAgent,
    PolicyResearchAgent,
)
from app.agents.tools import get_transaction_details
from app.database.session import SessionLocal
from app.models.entities import (
    AgentExecutionLog,
    Investigation,
    InvestigationEvidence,
    Transaction,
)
from app.services.risk_scoring import compute_composite_risk

logger = logging.getLogger("finguard.workflow")

_fraud_agent = FraudAnalysisAgent()
_behavioral_agent = BehavioralAnalysisAgent()
_graph_agent = GraphInvestigationAgent()
_policy_agent = PolicyResearchAgent()
_report_agent = InvestigationReportAgent()


class InvestigationState(TypedDict, total=False):
    run_id: str
    transaction_id: str
    force_deep_investigation: bool
    is_valid: bool
    validation_error: str | None
    routing_mode: str  # "deep_parallel" | "fast_triage"
    transaction: dict[str, Any]
    fraud_analysis: dict[str, Any]
    behavioral_analysis: dict[str, Any]
    graph_analysis: dict[str, Any]
    policy_results: dict[str, Any]
    risk_assessment: dict[str, Any]
    report: dict[str, Any]
    human_review_status: str
    # Append-only logs collected safely across parallel branches
    agent_logs: Annotated[list[dict[str, Any]], operator.add]
    workflow_trace: Annotated[list[str], operator.add]


def execute_with_retry(fn, agent_name: str, max_retries: int = 2, tool_calls: list[str] | None = None):
    """Run an agent callable with bounded retries and honest error reporting."""
    last_exc: Exception | None = None
    t0 = time.perf_counter()
    for attempt in range(1, max_retries + 1):
        try:
            result = fn()
            dur = round((time.perf_counter() - t0) * 1000.0, 2)
            trace = AgentTraceEntry(
                agent_name=agent_name,
                status="success",
                duration_ms=dur,
                attempt=attempt,
                tool_calls=tool_calls or [],
            )
            return result, trace.model_dump()
        except Exception as exc:
            last_exc = exc
            logger.warning("%s attempt %d/%d failed: %s", agent_name, attempt, max_retries, exc)
    dur = round((time.perf_counter() - t0) * 1000.0, 2)
    trace = AgentTraceEntry(
        agent_name=agent_name,
        status="error",
        duration_ms=dur,
        attempt=max_retries,
        tool_calls=tool_calls or [],
        error_message=str(last_exc),
    )
    return None, trace.model_dump()


def _node_validate(state: InvestigationState) -> dict[str, Any]:
    tid = state["transaction_id"]

    def _run():
        with SessionLocal() as db:
            return get_transaction_details(db, tid)

    res, log = execute_with_retry(_run, "TransactionValidation", tool_calls=["get_transaction_details"])
    if not res or not res.get("found"):
        log["status"] = "error"
        log["output_summary"] = f"Transaction {tid} not found."
        return {
            "is_valid": False,
            "validation_error": f"Transaction '{tid}' does not exist in database.",
            "agent_logs": [log],
            "workflow_trace": ["TransactionValidation:FAILED"],
        }

    log["output_summary"] = f"Validated {res['transaction_id']} ({res['tx_type']} ${res['amount']:,.2f})."
    return {
        "is_valid": True,
        "validation_error": None,
        "transaction": res,
        "agent_logs": [log],
        "workflow_trace": ["TransactionValidation:OK"],
    }


def _route_after_validation(state: InvestigationState) -> str:
    return "fraud_analysis" if state.get("is_valid") else "end_invalid"


def _node_fraud_analysis(state: InvestigationState) -> dict[str, Any]:
    tx = state["transaction"]

    def _run():
        return _fraud_agent.run(tx).model_dump()

    res, log = execute_with_retry(
        _run,
        FraudAnalysisAgent.name,
        tool_calls=["predict_fraud", "get_anomaly_score", "get_model_explanation"],
    )
    if res is None:
        res = {"available": False, "transaction_id": tx.get("transaction_id", "UNKNOWN"), "error": log["error_message"]}
        log["output_summary"] = f"Fraud analysis tool error: {log['error_message']}"
    elif res.get("available"):
        anom = res.get("anomaly") or {}
        exp = res.get("explanation") or {}
        log["output_summary"] = (
            f"ML prob={res['fraud_probability']:.3f}, anomaly={anom.get('classification', 'N/A')} "
            f"({anom.get('normalized_anomaly_score', 0):.2f}), explainer={exp.get('method', 'N/A')}."
        )
    else:
        log["status"] = "partial"
        log["output_summary"] = f"Model unavailable: {res.get('error')}"

    return {
        "fraud_analysis": res,
        "agent_logs": [log],
        "workflow_trace": ["FraudAnalysisAgent"],
    }


def _route_after_fraud_analysis(state: InvestigationState) -> list[str]:
    """Conditional routing: full 3-agent parallel fan-out for elevated/anomalous/forced cases."""
    fraud = state.get("fraud_analysis") or {}
    prob = float(fraud.get("fraud_probability") or 0.0) if fraud.get("available") else 1.0
    is_anom = bool((fraud.get("anomaly") or {}).get("is_anomaly", False))
    force_deep = bool(state.get("force_deep_investigation", True))

    if force_deep or not fraud.get("available") or prob >= 0.15 or is_anom:
        return ["behavioral_analysis", "graph_investigation", "policy_research"]
    return ["behavioral_analysis", "skip_graph_triage", "policy_research"]


def _node_skip_graph_triage(state: InvestigationState) -> dict[str, Any]:
    """Explicitly records when low-risk fast triage bypasses multi-hop graph expansion."""
    tid = state["transaction"]["transaction_id"]
    out = GraphInvestigationOutput(
        found=False,
        skipped=True,
        transaction_id=tid,
        graph_risk_score=None,
        findings=["Fast-triage path: low ML probability and normal anomaly profile; graph expansion skipped."],
        caveat="Re-run with force_deep_investigation=True to inspect multi-hop neighborhood.",
    )
    log = AgentTraceEntry(
        agent_name="GraphInvestigationAgent",
        status="skipped",
        duration_ms=0.05,
        attempt=1,
        routing_note="fast_triage",
        tool_calls=[],
        output_summary="Skipped deep graph traversal on low-risk non-anomalous transaction.",
    ).model_dump()
    return {
        "routing_mode": "fast_triage",
        "graph_analysis": out.model_dump(),
        "agent_logs": [log],
        "workflow_trace": ["GraphInvestigationAgent:SKIPPED_FAST_TRIAGE"],
    }


def _node_behavioral_analysis(state: InvestigationState) -> dict[str, Any]:
    tx = state["transaction"]

    def _run():
        with SessionLocal() as db:
            return _behavioral_agent.run(db, tx).model_dump()

    res, log = execute_with_retry(_run, BehavioralAnalysisAgent.name, tool_calls=["analyze_transaction_history"])
    if res is None:
        res = {"available": False, "account_id": tx.get("origin_account_id"), "error": log["error_message"]}
        log["output_summary"] = f"Behavioral analysis failed: {log['error_message']}"
    elif res.get("available"):
        log["output_summary"] = (
            f"Analyzed {res['prior_tx_count']} prior tx(s); behavioral_score={res['behavioral_score']:.2f}; "
            f"{len(res['flags'])} flag(s)."
        )
    else:
        log["status"] = "partial"
        log["output_summary"] = f"Behavioral analysis unavailable: {res.get('error')}"
    return {
        "behavioral_analysis": res,
        "agent_logs": [log],
        "workflow_trace": ["BehavioralAnalysisAgent"],
    }


def _node_graph_investigation(state: InvestigationState) -> dict[str, Any]:
    tx = state["transaction"]

    def _run():
        return _graph_agent.run(tx["transaction_id"], max_hops=2).model_dump()

    res, log = execute_with_retry(_run, GraphInvestigationAgent.name, tool_calls=["explore_transaction_graph"])
    log["routing_note"] = "deep_parallel"
    if res is None:
        res = {"found": False, "skipped": False, "transaction_id": tx["transaction_id"], "graph_risk_score": None, "findings": [f"Graph tool error: {log['error_message']}"]}
        log["output_summary"] = f"Graph investigation failed: {log['error_message']}"
    elif res.get("found"):
        log["output_summary"] = (
            f"Explored {res['metrics'].get('neighborhood_node_count', 0)} nodes / "
            f"{res['metrics'].get('neighborhood_edge_count', 0)} edges; graph_score={res['graph_risk_score']:.2f}."
        )
    else:
        log["status"] = "partial"
        log["output_summary"] = "Transaction not found in active graph snapshot."
    return {
        "routing_mode": "deep_parallel",
        "graph_analysis": res,
        "agent_logs": [log],
        "workflow_trace": ["GraphInvestigationAgent"],
    }


def _node_policy_research(state: InvestigationState) -> dict[str, Any]:
    tx = state["transaction"]
    fraud = state.get("fraud_analysis") or {}

    def _run():
        return _policy_agent.run(tx, fraud, top_k=4).model_dump()

    res, log = execute_with_retry(_run, PolicyResearchAgent.name, tool_calls=["retrieve_investigation_policy"])
    if res is None:
        res = {"query": "", "backend_mode": "error", "has_relevant_context": False, "results": [], "note": log["error_message"]}
        log["output_summary"] = f"Policy retrieval error: {log['error_message']}"
    else:
        log["output_summary"] = f"Retrieved {len(res.get('results') or [])} policy passage(s) via {res.get('backend_mode', 'unknown')}."
    return {
        "policy_results": res,
        "agent_logs": [log],
        "workflow_trace": ["PolicyResearchAgent"],
    }


def _node_evidence_aggregation(state: InvestigationState) -> dict[str, Any]:
    t0 = time.perf_counter()
    fraud = state.get("fraud_analysis") or {}
    behav = state.get("behavioral_analysis") or {}
    graph = state.get("graph_analysis") or {}

    ml_p = fraud.get("fraud_probability") if fraud.get("available") else None
    anom_s = (
        (fraud.get("anomaly") or {}).get("normalized_anomaly_score")
        if fraud.get("available") and fraud.get("anomaly")
        else None
    )
    behav_s = behav.get("behavioral_score") if behav.get("available") else None
    graph_s = graph.get("graph_risk_score") if (graph.get("found") and not graph.get("skipped")) else None
    prior_cnt = int(behav.get("prior_tx_count", 0)) if behav.get("available") else 0

    risk = compute_composite_risk(
        ml_probability=ml_p,
        anomaly_score=anom_s,
        behavioral_score=behav_s,
        graph_score=graph_s,
        prior_tx_count=prior_cnt,
    )
    dur = round((time.perf_counter() - t0) * 1000.0, 2)
    log = AgentTraceEntry(
        agent_name="EvidenceAggregation",
        status="success",
        duration_ms=dur,
        attempt=1,
        routing_note=state.get("routing_mode", "deep_parallel"),
        tool_calls=["compute_composite_risk"],
        output_summary=(
            f"Composite score={risk['composite_risk_score']:.3f} ({risk['risk_category']}), "
            f"uncertainty={risk['uncertainty_level']}, missing={risk['missing_signals']}."
        ),
    ).model_dump()
    return {
        "risk_assessment": risk,
        "agent_logs": [log],
        "workflow_trace": ["EvidenceAggregation"],
    }


def _node_report_agent(state: InvestigationState) -> dict[str, Any]:
    bundle = {
        "transaction": state.get("transaction", {}),
        "fraud_analysis": state.get("fraud_analysis", {}),
        "behavioral_analysis": state.get("behavioral_analysis", {}),
        "graph_analysis": state.get("graph_analysis", {}),
        "policy_results": (state.get("policy_results") or {}).get("results", []),
        "risk_assessment": state.get("risk_assessment", {}),
    }

    def _run():
        return _report_agent.run(bundle).model_dump()

    report, log = execute_with_retry(_run, InvestigationReportAgent.name, tool_calls=["generate_investigation_report"])
    if report is None:
        report = {
            "summary": "Report synthesis unavailable due to tool error.",
            "supporting_evidence": [],
            "contradictory_evidence": [],
            "recommended_next_steps": ["Perform manual analyst review."],
            "uncertainty_notes": str(log["error_message"]),
            "llm_mode": "error_fallback",
            "grounding_warnings": [],
        }
        log["output_summary"] = f"Report agent error: {log['error_message']}"
    else:
        log["output_summary"] = f"Generated structured report via llm_mode={report.get('llm_mode', 'unknown')}."
    return {
        "report": report,
        "agent_logs": [log],
        "workflow_trace": ["InvestigationReportAgent"],
    }


def _node_human_review_gate(state: InvestigationState) -> dict[str, Any]:
    """Always hands off final disposition to a human analyst (zero automated account actions)."""
    log = AgentTraceEntry(
        agent_name="HumanReviewGate",
        status="success",
        duration_ms=0.1,
        attempt=1,
        output_summary="Case queued for human analyst review (status=Pending). Zero automated financial actions taken.",
    ).model_dump()
    return {
        "human_review_status": "Pending",
        "agent_logs": [log],
        "workflow_trace": ["HumanReviewGate:Pending"],
    }


def _node_end_invalid(_state: InvestigationState) -> dict[str, Any]:
    return {
        "human_review_status": "Invalid",
        "workflow_trace": ["END:InvalidTransaction"],
    }


def build_investigation_graph():
    """Compile the LangGraph StateGraph with conditional routing & parallel fan-out."""
    wf = StateGraph(InvestigationState)
    wf.add_node("validate", _node_validate)
    wf.add_node("end_invalid", _node_end_invalid)
    wf.add_node("fraud_analysis", _node_fraud_analysis)
    wf.add_node("behavioral_analysis", _node_behavioral_analysis)
    wf.add_node("graph_investigation", _node_graph_investigation)
    wf.add_node("skip_graph_triage", _node_skip_graph_triage)
    wf.add_node("policy_research", _node_policy_research)
    wf.add_node("evidence_aggregation", _node_evidence_aggregation)
    wf.add_node("report_agent", _node_report_agent)
    wf.add_node("human_review", _node_human_review_gate)

    wf.add_edge(START, "validate")
    wf.add_conditional_edges(
        "validate",
        _route_after_validation,
        {"fraud_analysis": "fraud_analysis", "end_invalid": "end_invalid"},
    )
    wf.add_edge("end_invalid", END)

    # Conditional parallel fan-out after Fraud Analysis
    wf.add_conditional_edges(
        "fraud_analysis",
        _route_after_fraud_analysis,
        ["behavioral_analysis", "graph_investigation", "skip_graph_triage", "policy_research"],
    )

    # Fan-in to Evidence Aggregation
    wf.add_edge("behavioral_analysis", "evidence_aggregation")
    wf.add_edge("graph_investigation", "evidence_aggregation")
    wf.add_edge("skip_graph_triage", "evidence_aggregation")
    wf.add_edge("policy_research", "evidence_aggregation")

    wf.add_edge("evidence_aggregation", "report_agent")
    wf.add_edge("report_agent", "human_review")
    wf.add_edge("human_review", END)

    return wf.compile()


_compiled_graph = None


def get_investigation_graph():
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = build_investigation_graph()
    return _compiled_graph


def run_and_persist_investigation(
    db: Session,
    transaction_id: str,
    assigned_user_id: int | None = None,
    force_deep_investigation: bool = True,
) -> Investigation:
    """Execute the LangGraph workflow and persist investigation, evidence, and agent logs."""
    run_id = f"RUN-{uuid.uuid4().hex[:10].upper()}"
    graph = get_investigation_graph()
    initial_state: InvestigationState = {
        "run_id": run_id,
        "transaction_id": transaction_id,
        "force_deep_investigation": force_deep_investigation,
        "agent_logs": [],
        "workflow_trace": [],
    }
    final_state = graph.invoke(initial_state)

    if not final_state.get("is_valid"):
        raise ValueError(final_state.get("validation_error") or f"Transaction '{transaction_id}' not found.")

    tx_data = final_state["transaction"]
    fraud = final_state.get("fraud_analysis") or {}
    behav = final_state.get("behavioral_analysis") or {}
    graph_res = final_state.get("graph_analysis") or {}
    policies = (final_state.get("policy_results") or {}).get("results") or []
    risk = final_state.get("risk_assessment") or {}
    report = final_state.get("report") or {}

    tx_orm = db.query(Transaction).filter(Transaction.id == tx_data["id"]).first()
    if not tx_orm:
        raise ValueError(f"Transaction '{transaction_id}' missing from DB.")

    inv_id = f"INV-{datetime.now(timezone.utc).strftime('%y%m%d')}-{uuid.uuid4().hex[:6].upper()}"
    ml_prob = fraud.get("fraud_probability") if fraud.get("available") else tx_orm.latest_fraud_prob
    anom_score = (
        (fraud.get("anomaly") or {}).get("normalized_anomaly_score")
        if fraud.get("available") and fraud.get("anomaly")
        else tx_orm.latest_anomaly_score
    )

    inv = Investigation(
        investigation_id=inv_id,
        transaction_ref_id=tx_orm.id,
        assigned_user_id=assigned_user_id,
        status="Pending",
        fraud_probability=ml_prob,
        anomaly_score=anom_score,
        behavioral_score=behav.get("behavioral_score") if behav.get("available") else None,
        graph_score=graph_res.get("graph_risk_score") if (graph_res.get("found") and not graph_res.get("skipped")) else None,
        composite_risk_score=float(risk.get("composite_risk_score", 0.0)),
        risk_category=risk.get("risk_category", "LOW"),
        uncertainty_level=risk.get("uncertainty_level", "MEDIUM"),
        missing_signals=risk.get("missing_signals", []),
        llm_mode=report.get("llm_mode", "deterministic_offline"),
        summary=report.get("summary", "Investigation completed."),
        supporting_evidence=report.get("supporting_evidence", []),
        contradictory_evidence=report.get("contradictory_evidence", []),
        recommended_next_steps=report.get("recommended_next_steps", []),
        uncertainty_notes=report.get("uncertainty_notes"),
        risk_breakdown=risk,
        behavioral_findings=behav,
        graph_findings={k: v for k, v in graph_res.items() if k not in ("nodes", "edges")},
        policy_citations=policies,
        workflow_trace=final_state.get("workflow_trace", []),
    )
    db.add(inv)
    db.flush()

    if fraud.get("available"):
        db.add(
            InvestigationEvidence(
                investigation_ref_id=inv.id,
                source_agent="FraudAnalysisAgent",
                evidence_type="ml",
                stance="supporting" if (ml_prob or 0) >= 0.5 else "contradictory",
                title=f"Supervised ML Prediction ({fraud.get('model_name')})",
                detail=f"Estimated fraud probability {(ml_prob or 0)*100:.1f}% vs threshold {fraud.get('decision_threshold', 0.5):.2f}.",
                confidence=ml_prob,
                reference_id=fraud.get("model_version"),
                payload={"explanation": fraud.get("explanation")},
            )
        )
        if fraud.get("anomaly"):
            a = fraud["anomaly"]
            db.add(
                InvestigationEvidence(
                    investigation_ref_id=inv.id,
                    source_agent="FraudAnalysisAgent",
                    evidence_type="anomaly",
                    stance="supporting" if a.get("is_anomaly") else "neutral",
                    title=f"Isolation Forest Anomaly ({a.get('classification')})",
                    detail=f"Normalized anomaly score {a.get('normalized_anomaly_score', 0):.3f}.",
                    confidence=a.get("normalized_anomaly_score"),
                    reference_id="isolation_forest",
                    payload={"signals": a.get("contributing_signals", [])},
                )
            )

    if behav.get("available"):
        for flag in behav.get("flags", []):
            db.add(
                InvestigationEvidence(
                    investigation_ref_id=inv.id,
                    source_agent="BehavioralAnalysisAgent",
                    evidence_type="behavioral",
                    stance="supporting",
                    title="Behavioral Deviation Signal",
                    detail=flag,
                    confidence=behav.get("behavioral_score"),
                    reference_id=tx_orm.origin_account_id,
                )
            )

    if graph_res.get("found") and not graph_res.get("skipped"):
        for gf in (graph_res.get("findings") or [])[:4]:
            db.add(
                InvestigationEvidence(
                    investigation_ref_id=inv.id,
                    source_agent="GraphInvestigationAgent",
                    evidence_type="graph",
                    stance="supporting" if (graph_res.get("graph_risk_score") or 0) >= 0.25 else "neutral",
                    title="Graph Relationship Finding",
                    detail=gf,
                    confidence=graph_res.get("graph_risk_score"),
                    reference_id=tx_orm.transaction_id,
                )
            )

    for pol in policies:
        db.add(
            InvestigationEvidence(
                investigation_ref_id=inv.id,
                source_agent="PolicyResearchAgent",
                evidence_type="policy",
                stance="neutral",
                title=f"{pol.get('document_name')} ({pol.get('doc_id')})",
                detail=pol.get("passage", "")[:400],
                confidence=pol.get("score"),
                reference_id=pol.get("chunk_id"),
                payload={"source": pol.get("source"), "is_educational_example": True},
            )
        )

    for log in final_state.get("agent_logs", []):
        db.add(
            AgentExecutionLog(
                investigation_ref_id=inv.id,
                run_id=run_id,
                agent_name=log.get("agent_name", "unknown"),
                status=log.get("status", "success"),
                duration_ms=float(log.get("duration_ms", 0.0)),
                attempt=int(log.get("attempt", 1)),
                tool_calls=log.get("tool_calls", []),
                output_summary=log.get("output_summary"),
                error_message=log.get("error_message"),
            )
        )

    tx_orm.latest_fraud_prob = ml_prob
    tx_orm.latest_anomaly_score = anom_score
    tx_orm.latest_risk_score = inv.composite_risk_score
    tx_orm.latest_risk_level = inv.risk_category
    tx_orm.investigation_status = "Pending"

    db.commit()
    db.refresh(inv)
    return inv
