"""Unit & integration tests for individual FinGuard AI agents and the LangGraph workflow."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "backend"))

from app.agents.llm_provider import DeterministicOfflineLLM, GeminiLLMProvider  # noqa: E402
from app.agents.schemas import (  # noqa: E402
    BehavioralAnalysisOutput,
    FraudAnalysisOutput,
    GraphInvestigationOutput,
    InvestigationReportOutput,
    PolicyResearchOutput,
)
from app.agents.specialists import (  # noqa: E402
    BehavioralAnalysisAgent,
    FraudAnalysisAgent,
    GraphInvestigationAgent,
    InvestigationReportAgent,
    PolicyResearchAgent,
)
from app.agents.workflow import (  # noqa: E402
    _route_after_fraud_analysis,
    build_investigation_graph,
    execute_with_retry,
)
from app.database.session import SessionLocal  # noqa: E402
from app.graph.engine import get_graph_engine  # noqa: E402
from app.ml.predictor import get_prediction_service  # noqa: E402
from app.models.entities import Transaction  # noqa: E402


@pytest.fixture(scope="module")
def sample_tx_record() -> dict:
    get_prediction_service().load()
    with SessionLocal() as db:
        get_graph_engine().build_from_db(db)
        tx = (
            db.query(Transaction)
            .filter(Transaction.latest_risk_level == "HIGH")
            .order_by(Transaction.latest_risk_score.desc())
            .first()
        )
        assert tx is not None, "Expected seeded high-risk transaction in DB."
        return {
            "id": tx.id,
            "transaction_id": tx.transaction_id,
            "step": int(tx.step),
            "timestamp": tx.timestamp.isoformat() if tx.timestamp else None,
            "tx_type": tx.tx_type,
            "amount": float(tx.amount),
            "origin_account_id": tx.origin_account_id,
            "dest_account_id": tx.dest_account_id,
            "merchant_id": tx.merchant_id,
            "oldbalance_org": float(tx.oldbalance_org),
            "newbalance_orig": float(tx.newbalance_orig),
            "oldbalance_dest": float(tx.oldbalance_dest),
            "newbalance_dest": float(tx.newbalance_dest),
        }


def test_fraud_analysis_agent_real_model(sample_tx_record: dict):
    agent = FraudAnalysisAgent()
    out = agent.run(sample_tx_record)
    assert isinstance(out, FraudAnalysisOutput)
    assert out.available is True
    assert 0.0 <= (out.fraud_probability or 0.0) <= 1.0
    assert out.anomaly is not None
    assert out.explanation is not None
    assert len(out.explanation["top_contributions"]) > 0


def test_behavioral_analysis_agent_real_db(sample_tx_record: dict):
    agent = BehavioralAnalysisAgent()
    with SessionLocal() as db:
        out = agent.run(db, sample_tx_record)
    assert isinstance(out, BehavioralAnalysisOutput)
    assert out.available is True
    assert out.account_id == sample_tx_record["origin_account_id"]
    assert 0.0 <= (out.behavioral_score or 0.0) <= 1.0


def test_graph_investigation_agent_real_networkx(sample_tx_record: dict):
    agent = GraphInvestigationAgent()
    out = agent.run(sample_tx_record["transaction_id"], max_hops=2)
    assert isinstance(out, GraphInvestigationOutput)
    assert out.found is True
    assert out.skipped is False
    assert len(out.nodes) >= 1
    assert len(out.findings) >= 1


def test_policy_research_agent_real_chromadb(sample_tx_record: dict):
    agent = PolicyResearchAgent()
    out = agent.run(sample_tx_record, {"fraud_probability": 0.91}, top_k=3)
    assert isinstance(out, PolicyResearchOutput)
    assert out.has_relevant_context is True
    assert len(out.results) >= 1
    assert all(r.is_educational_example for r in out.results)


def test_report_agent_and_grounding_guard():
    class HallucinatingLLM(DeterministicOfflineLLM):
        mode_label = "test_hallucinator"

        def generate_investigation_narrative(self, evidence_bundle):
            return {
                "summary": "Suspicious activity linked to TXN-999999999 and TXN-100001.",
                "supporting_evidence": ["Link to TXN-888888888"],
                "contradictory_evidence": [],
                "recommended_next_steps": ["Review manually"],
                "uncertainty_notes": "",
                "llm_mode": self.mode_label,
            }

    agent = InvestigationReportAgent(llm_provider=HallucinatingLLM())
    rep = agent.run({"transaction": {"transaction_id": "TXN-100001"}})
    assert isinstance(rep, InvestigationReportOutput)
    assert len(rep.grounding_warnings) == 1
    assert "TXN-999999999" in rep.grounding_warnings[0]
    assert "TXN-888888888" in rep.grounding_warnings[0]


def test_gemini_provider_falls_back_cleanly_on_bad_json():
    provider = GeminiLLMProvider(api_key="fake-key", model="gemini-2.5-flash")
    with patch.object(provider, "_call_gemini", return_value="NOT VALID JSON {{{"):
        out = provider.generate_investigation_narrative(
            {"transaction": {"transaction_id": "TXN-100", "tx_type": "TRANSFER", "amount": 500.0}}
        )
    assert out["llm_mode"] == "deterministic_offline_fallback"
    assert "TXN-100" in out["summary"]


def test_execute_with_retry_handles_failures_honestly():
    attempts = {"count": 0}

    def _boom():
        attempts["count"] += 1
        raise RuntimeError("Simulated tool timeout")

    res, trace = execute_with_retry(_boom, "FlakyAgent", max_retries=2, tool_calls=["tool_x"])
    assert res is None
    assert attempts["count"] == 2
    assert trace["status"] == "error"
    assert trace["attempt"] == 2
    assert "Simulated tool timeout" in trace["error_message"]


def test_conditional_routing_logic():
    deep = _route_after_fraud_analysis(
        {
            "fraud_analysis": {"available": True, "fraud_probability": 0.82, "anomaly": {"is_anomaly": False}},
            "force_deep_investigation": False,
        }
    )
    assert "graph_investigation" in deep

    fast = _route_after_fraud_analysis(
        {
            "fraud_analysis": {"available": True, "fraud_probability": 0.01, "anomaly": {"is_anomaly": False}},
            "force_deep_investigation": False,
        }
    )
    assert "skip_graph_triage" in fast
    assert "graph_investigation" not in fast


def test_langgraph_complete_workflow_valid_and_invalid(sample_tx_record: dict):
    wf = build_investigation_graph()

    # Invalid transaction conditional route -> END
    bad_state = wf.invoke({"run_id": "RUN-BAD", "transaction_id": "TXN-DOES-NOT-EXIST", "agent_logs": [], "workflow_trace": []})
    assert bad_state["is_valid"] is False
    assert bad_state["human_review_status"] == "Invalid"
    assert "END:InvalidTransaction" in bad_state["workflow_trace"]

    # Valid high-risk transaction -> full parallel fan-out -> HumanReviewGate
    good_state = wf.invoke(
        {
            "run_id": "RUN-GOOD",
            "transaction_id": sample_tx_record["transaction_id"],
            "force_deep_investigation": True,
            "agent_logs": [],
            "workflow_trace": [],
        }
    )
    assert good_state["is_valid"] is True
    assert good_state["human_review_status"] == "Pending"
    assert good_state["fraud_analysis"]["available"] is True
    assert good_state["behavioral_analysis"]["available"] is True
    assert good_state["graph_analysis"]["found"] is True
    assert good_state["policy_results"]["has_relevant_context"] is True
    assert good_state["risk_assessment"]["is_calibrated_probability"] is False
    assert good_state["report"]["llm_mode"] in ("deterministic_offline", "deterministic_offline_fallback") or good_state["report"]["llm_mode"].startswith("gemini:")
    assert len(good_state["agent_logs"]) >= 8
