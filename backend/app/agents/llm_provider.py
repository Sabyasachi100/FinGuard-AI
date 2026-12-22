"""LLM Provider Abstraction supporting Gemini API and deterministic offline mode.

Never pretends mock/offline synthesis came from a live LLM.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any

from app.core.config import get_settings

logger = logging.getLogger("finguard.llm")


class BaseLLMProvider(ABC):
    mode_label: str = "unknown"
    is_live: bool = False

    @abstractmethod
    def generate_investigation_narrative(self, evidence_bundle: dict[str, Any]) -> dict[str, Any]:
        """Generate grounded summary, supporting/contradictory points, and next steps."""

    @abstractmethod
    def answer_chat(self, question: str, tool_context: dict[str, Any]) -> str:
        """Synthesize a concise, grounded response strictly from backend tool context."""


class DeterministicOfflineLLM(BaseLLMProvider):
    """Structured deterministic synthesis grounded exclusively in verified tool outputs."""

    mode_label = "deterministic_offline"
    is_live = False

    def generate_investigation_narrative(self, evidence_bundle: dict[str, Any]) -> dict[str, Any]:
        tx = evidence_bundle.get("transaction", {})
        fraud = evidence_bundle.get("fraud_analysis", {})
        behav = evidence_bundle.get("behavioral_analysis", {})
        graph = evidence_bundle.get("graph_analysis", {})
        policies = evidence_bundle.get("policy_results", [])
        risk = evidence_bundle.get("risk_assessment", {})

        tid = tx.get("transaction_id", "UNKNOWN")
        amt = tx.get("amount", 0.0)
        tx_type = tx.get("tx_type", "UNKNOWN")
        ml_prob = fraud.get("fraud_probability")
        anom_cls = fraud.get("anomaly", {}).get("classification", "Unavailable")
        anom_score = fraud.get("anomaly", {}).get("normalized_anomaly_score")
        comp = risk.get("composite_risk_score", 0.0)
        cat = risk.get("risk_category", "LOW")
        unc = risk.get("uncertainty_level", "MEDIUM")

        supporting: list[str] = []
        contradictory: list[str] = []

        if ml_prob is not None:
            if ml_prob >= 0.5:
                supporting.append(
                    f"Supervised model ({fraud.get('model_name', 'classifier')}) estimates fraud probability at "
                    f"{ml_prob * 100:.1f}% (above decision threshold {fraud.get('decision_threshold', 0.5):.2f})."
                )
            else:
                contradictory.append(
                    f"Supervised model probability is relatively low ({ml_prob * 100:.1f}%)."
                )
            top_feats = (fraud.get("explanation") or {}).get("top_contributions") or []
            pos_feats = [f"{f['feature']} ({f['contribution']:+.3f})" for f in top_feats if f["contribution"] > 0][:3]
            neg_feats = [f"{f['feature']} ({f['contribution']:+.3f})" for f in top_feats if f["contribution"] < 0][:2]
            if pos_feats:
                supporting.append(f"Top risk-increasing model attributions: {', '.join(pos_feats)}.")
            if neg_feats:
                contradictory.append(f"Top risk-reducing model attributions: {', '.join(neg_feats)}.")

        if anom_score is not None:
            if anom_cls != "Normal":
                supporting.append(
                    f"Independent Isolation Forest flagged transaction as '{anom_cls}' (score {anom_score:.2f})."
                )
            else:
                contradictory.append(
                    f"Isolation Forest classified behavioral profile as 'Normal' (score {anom_score:.2f})."
                )

        for sig in behav.get("flags", []):
            supporting.append(f"Behavioral signal: {sig}")
        if not behav.get("flags") and behav.get("available"):
            contradictory.append("No major historical velocity or spending-ratio deviations triggered.")

        if graph.get("found"):
            g_score = graph.get("graph_risk_score", 0.0)
            if g_score >= 0.25:
                for f in (graph.get("findings") or [])[:2]:
                    supporting.append(f"Graph intelligence: {f}")
            else:
                contradictory.append("Neighborhood graph shows no high-risk pass-through or cluster concentration.")

        if not supporting:
            supporting.append("No strong fraud indicators exceeded heuristic alert thresholds across available tools.")
        if not contradictory:
            contradictory.append("Limited mitigating evidence observed in the available record window.")

        next_steps = [
            f"Human analyst review required (do not automate account action): inspect {tid} balance reconciliation and counterparty history.",
        ]
        if cat == "HIGH":
            next_steps.append("Prioritize in Escalation Review queue; verify companion CASH_OUT/pass-through activity across adjacent steps.")
            next_steps.append("Document corroborating and contradictory findings before selecting Escalated or False Positive.")
        elif cat == "MEDIUM":
            next_steps.append("Compare transaction against 7-day account cadence and confirm whether counterparty is recurring.")
        else:
            next_steps.append("Retain in routine monitoring unless linked to an active escalated cluster or external customer report.")

        if policies:
            doc_names = ", ".join(sorted({p.get("document_name", "Policy") for p in policies[:3]}))
            next_steps.append(f"Cross-check retrieved educational guidance: {doc_names}.")

        unc_reasons = risk.get("uncertainty_reasons") or []
        unc_notes = " ".join(unc_reasons) if unc_reasons else "All core evidence families reported consistent signals."

        prob_str = f"{ml_prob * 100:.1f}%" if ml_prob is not None else "unavailable"
        summary = (
            f"[Deterministic Offline Synthesis — No live LLM invoked] "
            f"Transaction {tid} ({tx_type}, ${amt:,.2f}) received a composite triage score of {comp:.2f} "
            f"({cat} Risk; uncertainty: {unc}). "
            f"Calibrated ML fraud probability: {prob_str}; Isolation Forest anomaly state: {anom_cls}. "
            f"Supporting indicators: {len(supporting)}; mitigating/contradictory observations: {len(contradictory)}. "
            f"Human judgment is required for final disposition."
        )

        return {
            "summary": summary,
            "supporting_evidence": supporting,
            "contradictory_evidence": contradictory,
            "recommended_next_steps": next_steps,
            "uncertainty_notes": unc_notes,
            "llm_mode": self.mode_label,
        }

    def answer_chat(self, question: str, tool_context: dict[str, Any]) -> str:
        parts = ["**[Offline Grounded Synthesis — no live LLM key configured]**\n"]

        if tool_context.get("tx_detail"):
            tx = tool_context["tx_detail"]
            parts.append(
                f"**Transaction `{tx['transaction_id']}`**: {tx['tx_type']} of **${tx['amount']:,.2f}** "
                f"from `{tx['origin_account_id']}` to `{tx.get('merchant_id') or tx.get('dest_account_id') or 'N/A'}` "
                f"(ML probability: **{tx['latest_fraud_prob']*100:.1f}%** if available, risk level: **{tx['latest_risk_level']}**, "
                f"status: **{tx['investigation_status']}**)."
                if tx.get("latest_fraud_prob") is not None
                else f"**Transaction `{tx['transaction_id']}`**: {tx['tx_type']} of **${tx['amount']:,.2f}**."
            )

        if tool_context.get("prediction"):
            p = tool_context["prediction"]
            parts.append(
                f"\n**Model Prediction ({p.get('model_name')})**: probability **{p['fraud_probability']*100:.1f}%** "
                f"(threshold `{p['decision_threshold']}`, anomaly: **{p['anomaly']['classification']}** / `{p['anomaly']['normalized_anomaly_score']:.2f}`)."
            )
            contribs = (p.get("explanation") or {}).get("top_contributions") or []
            if contribs:
                bullets = "\n".join(
                    f"- `{c['feature']}` = `{c['value']}` ({c['contribution']:+.4f}, {c['direction'].replace('_', ' ')})"
                    for c in contribs[:5]
                )
                parts.append(f"\n**Top Feature Attributions (correlation, not causation)**:\n{bullets}")

        if tool_context.get("graph"):
            gr = tool_context["graph"]
            if gr.get("found"):
                parts.append(
                    f"\n**Graph Findings** (risk indicator `{gr['graph_risk_score']:.2f}`, "
                    f"{gr['metrics'].get('neighborhood_node_count', 0)} nodes):\n"
                    + "\n".join(f"- {f}" for f in (gr.get("findings") or [])[:4])
                )

        if tool_context.get("comparison"):
            cmp_list = tool_context["comparison"]
            if cmp_list:
                lines = "\n".join(
                    f"- `{t['transaction_id']}`: {t['tx_type']} **${t['amount']:,.2f}**, "
                    f"ML prob `{(t['latest_fraud_prob'] or 0)*100:.1f}%`, risk **{t['latest_risk_level']}**"
                    for t in cmp_list
                )
                parts.append(f"\n**Comparison Snapshot**:\n{lines}")

        if tool_context.get("policies"):
            pol = tool_context["policies"]
            if pol.get("has_relevant_context"):
                lines = "\n".join(
                    f"- **{r['document_name']}** (`{r['doc_id']}`, score `{r['score']:.2f}`): {r['passage'][:220]}..."
                    for r in pol["results"][:3]
                )
                parts.append(f"\n**Retrieved Educational Policy Passages**:\n{lines}")
            else:
                parts.append("\n**Knowledge Base**: No policy passages met the relevance threshold for this query.")

        if tool_context.get("history"):
            h = tool_context["history"]
            parts.append(
                f"\n**Account History (`{h.get('account_id')}`)**: {h.get('tx_count', 0)} transactions observed, "
                f"avg **${h.get('avg_amount', 0):,.2f}**, max **${h.get('max_amount', 0):,.2f}**."
            )

        if len(parts) == 1:
            parts.append(
                "I could not find matching transaction records or policy passages for that query. "
                "Try referencing a transaction ID (e.g., `TXN-100001`), asking to compare high-risk transactions, "
                "or asking about investigation policies such as mule chains, escalation, or SHAP explainability."
            )

        parts.append("\n*Reminder: FinGuard AI is an educational prototype; human analysts make all final decisions.*")
        return "\n".join(parts)


class GeminiLLMProvider(BaseLLMProvider):
    """Google Gemini API provider using official google-genai SDK with safe fallback."""

    def __init__(self, api_key: str, model: str = "gemini-2.5-flash") -> None:
        self.api_key = api_key
        self.model = model
        self.mode_label = f"gemini:{model}"
        self.is_live = True
        self._fallback = DeterministicOfflineLLM()

    def _call_gemini(self, prompt: str, system_instruction: str) -> str:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=self.api_key)
        response = client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.15,
                max_output_tokens=900,
            ),
        )
        return (response.text or "").strip()

    def generate_investigation_narrative(self, evidence_bundle: dict[str, Any]) -> dict[str, Any]:
        import json

        system = (
            "You are FinGuard AI's Investigation Report Agent. Produce concise, strictly evidence-grounded "
            "fraud investigation reports. NEVER invent numbers, transactions, accounts, or policies absent "
            "from the provided JSON evidence bundle. Distinguish model correlation from causation and remind "
            "readers that humans make all final decisions. Respond strictly as JSON with keys: "
            "summary (str), supporting_evidence (list[str]), contradictory_evidence (list[str]), "
            "recommended_next_steps (list[str]), uncertainty_notes (str)."
        )
        prompt = f"Evidence bundle:\n{json.dumps(evidence_bundle, default=str)[:12000]}"
        try:
            raw = self._call_gemini(prompt, system)
            cleaned = raw.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
            parsed = json.loads(cleaned)
            if not isinstance(parsed, dict) or not str(parsed.get("summary", "")).strip():
                raise ValueError("Gemini response missing required 'summary' field.")
            from app.agents.schemas import InvestigationReportOutput

            validated = InvestigationReportOutput(
                summary=str(parsed["summary"]).strip(),
                supporting_evidence=[str(x) for x in parsed.get("supporting_evidence", [])],
                contradictory_evidence=[str(x) for x in parsed.get("contradictory_evidence", [])],
                recommended_next_steps=[str(x) for x in parsed.get("recommended_next_steps", [])],
                uncertainty_notes=str(parsed.get("uncertainty_notes", "")),
                llm_mode=self.mode_label,
            )
            return validated.model_dump()
        except Exception as exc:
            logger.warning("Gemini API call failed (%s); falling back to deterministic offline synthesis.", exc)
            out = self._fallback.generate_investigation_narrative(evidence_bundle)
            out["llm_mode"] = "deterministic_offline_fallback"
            out["uncertainty_notes"] = f"Live Gemini call failed ({exc}). " + out.get("uncertainty_notes", "")
            return out

    def answer_chat(self, question: str, tool_context: dict[str, Any]) -> str:
        import json

        system = (
            "You are the FinGuard AI Investigation Assistant. Answer ONLY using facts in the tool_context JSON. "
            "Never fabricate transaction IDs, scores, accounts, or citations. If information is missing, say so explicitly. "
            "Label synthetic educational policies clearly and state that humans remain accountable for decisions."
        )
        prompt = f"User question: {question}\n\nVerified tool_context:\n{json.dumps(tool_context, default=str)[:12000]}"
        try:
            return self._call_gemini(prompt, system)
        except Exception as exc:
            logger.warning("Gemini chat failed (%s); using offline fallback.", exc)
            return self._fallback.answer_chat(question, tool_context)


def get_llm_provider() -> BaseLLMProvider:
    settings = get_settings()
    if settings.is_live_llm:
        return GeminiLLMProvider(api_key=settings.gemini_api_key.strip(), model=settings.gemini_model)
    return DeterministicOfflineLLM()
