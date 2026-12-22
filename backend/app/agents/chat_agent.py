"""Grounded AI Investigation Chat Orchestrator.

Parses user intent, invokes real backend tools (DB lookup, ML prediction, SHAP,
NetworkX graph, ChromaDB RAG, transaction comparison), and generates an
evidence-grounded answer via the configured LLM provider.
"""

from __future__ import annotations

import re
import time
from typing import Any

from sqlalchemy.orm import Session

from app.agents.llm_provider import get_llm_provider
from app.agents.tools import (
    analyze_transaction_history,
    compare_transactions_tool,
    explore_transaction_graph,
    get_transaction_details,
    predict_fraud_tool,
    retrieve_investigation_policy,
)
from app.models.entities import Transaction

TX_ID_REGEX = re.compile(r"\bTXN-\d+\b", re.IGNORECASE)


def run_chat_query(
    db: Session,
    message: str,
    focus_transaction_id: str | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    q_lower = (message or "").lower()
    found_ids = [m.upper() for m in TX_ID_REGEX.findall(message or "")]
    if focus_transaction_id and focus_transaction_id.upper() not in found_ids:
        found_ids.insert(0, focus_transaction_id.upper())

    tool_context: dict[str, Any] = {}
    tools_invoked: list[dict[str, Any]] = []
    citations: list[dict[str, Any]] = []

    # 1. Comparison intent
    if ("compare" in q_lower and len(found_ids) >= 2) or ("top" in q_lower and "suspicious" in q_lower):
        if len(found_ids) >= 2:
            cmp_data = compare_transactions_tool(db, found_ids[:4])
        else:
            top_rows = (
                db.query(Transaction)
                .order_by(Transaction.latest_risk_score.desc().nullslast())
                .limit(4)
                .all()
            )
            cmp_data = compare_transactions_tool(db, [r.transaction_id for r in top_rows])
        tool_context["comparison"] = cmp_data
        tools_invoked.append({"tool": "compare_transactions", "status": "ok", "count": len(cmp_data)})

    # 2. Primary transaction grounding
    if found_ids:
        target_id = found_ids[0]
        tx_detail = get_transaction_details(db, target_id)
        if tx_detail.get("found"):
            tool_context["tx_detail"] = tx_detail
            tools_invoked.append({"tool": "get_transaction_details", "status": "ok", "target": target_id})

            # Always pull prediction + SHAP when explaining/why/risk/model/flagged/summary
            if any(k in q_lower for k in ("why", "flag", "risk", "model", "explain", "shap", "score", "summary", "report", "predict", "indicat")):
                pred = predict_fraud_tool(tx_detail, include_explanation=True)
                if pred.get("available"):
                    tool_context["prediction"] = pred
                    tools_invoked.append({"tool": "predict_fraud+shap", "status": "ok", "target": target_id})

            if any(k in q_lower for k in ("related", "graph", "network", "account", "device", "ip", "cluster", "connect", "merchant", "summary", "report")):
                gr = explore_transaction_graph(target_id, max_hops=2)
                tool_context["graph"] = gr
                tools_invoked.append({"tool": "explore_transaction_graph", "status": "ok" if gr.get("found") else "miss", "target": target_id})

            if any(k in q_lower for k in ("history", "behavior", "behaviour", "pattern", "velocity", "spend", "summary", "report")):
                hist = analyze_transaction_history(db, tx_detail)
                if hist.get("available"):
                    tool_context["history"] = hist
                    tools_invoked.append({"tool": "analyze_transaction_history", "status": "ok", "target": target_id})
        else:
            tools_invoked.append({"tool": "get_transaction_details", "status": "not_found", "target": target_id})

    # 3. RAG policy retrieval when policy/guideline/sop/escalate/how/what/responsible/summary asked
    if any(k in q_lower for k in ("policy", "policies", "guideline", "sop", "escalat", "playbook", "rule", "responsible", "shap", "graph", "mule", "structur", "dormant", "false positive", "methodology", "summary", "report", "how", "procedure")) or not tool_context:
        pol = retrieve_investigation_policy(query=message, top_k=3)
        tool_context["policies"] = pol
        tools_invoked.append({
            "tool": "retrieve_investigation_policy",
            "status": "ok" if pol.get("has_relevant_context") else "no_match",
            "backend": pol.get("backend_mode"),
            "hits": len(pol.get("results") or []),
        })
        for r in pol.get("results") or []:
            citations.append(
                {
                    "doc_id": r.get("doc_id"),
                    "document_name": r.get("document_name"),
                    "heading": r.get("heading"),
                    "score": r.get("score"),
                    "filename": r.get("filename"),
                }
            )

    # 4. Synthesize response via configured LLM provider
    llm = get_llm_provider()
    answer = llm.answer_chat(message, tool_context)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return {
        "answer": answer,
        "llm_mode": llm.mode_label,
        "is_live_llm": llm.is_live,
        "referenced_transactions": found_ids,
        "tools_invoked": tools_invoked,
        "citations": citations,
        "latency_ms": latency_ms,
    }
