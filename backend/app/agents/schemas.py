"""Strict Pydantic schemas for FinGuard AI multi-agent inputs, outputs, and traces."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class ToolCallRecord(BaseModel):
    tool_name: str
    status: Literal["ok", "partial", "error", "skipped"] = "ok"
    duration_ms: float = 0.0
    error: str | None = None


class AgentTraceEntry(BaseModel):
    agent_name: str
    status: Literal["success", "partial", "error", "skipped"]
    duration_ms: float = 0.0
    attempt: int = 1
    routing_note: str | None = None
    tool_calls: list[str] = Field(default_factory=list)
    output_summary: str = ""
    error_message: str | None = None


class FraudAnalysisOutput(BaseModel):
    available: bool = False
    transaction_id: str
    fraud_probability: float | None = Field(default=None, ge=0.0, le=1.0)
    predicted_class: int | None = None
    decision_threshold: float | None = None
    risk_category: str = "UNKNOWN"
    model_name: str | None = None
    model_version: str | None = None
    is_calibrated: bool = False
    anomaly: dict[str, Any] | None = None
    explanation: dict[str, Any] | None = None
    error: str | None = None


class BehavioralAnalysisOutput(BaseModel):
    available: bool = False
    account_id: str | None = None
    prior_tx_count: int = 0
    avg_amount: float = 0.0
    max_amount: float = 0.0
    amount_ratio_to_avg: float = 1.0
    balance_drain_ratio: float = 0.0
    balance_reconciliation_error: float = 0.0
    velocity_1h: int = 0
    velocity_24h: int = 0
    time_since_prev_hours: float | None = None
    behavioral_score: float | None = Field(default=None, ge=0.0, le=1.0)
    flags: list[str] = Field(default_factory=list)
    recent_transactions: list[dict[str, Any]] = Field(default_factory=list)
    error: str | None = None


class GraphInvestigationOutput(BaseModel):
    found: bool = False
    skipped: bool = False
    transaction_id: str
    max_hops: int = 2
    graph_risk_score: float | None = Field(default=None, ge=0.0, le=1.0)
    findings: list[str] = Field(default_factory=list)
    metrics: dict[str, Any] = Field(default_factory=dict)
    shared_entities: dict[str, Any] = Field(default_factory=dict)
    pass_through_paths: list[dict[str, Any]] = Field(default_factory=list)
    related_high_risk_accounts: list[str] = Field(default_factory=list)
    nodes: list[dict[str, Any]] = Field(default_factory=list)
    edges: list[dict[str, Any]] = Field(default_factory=list)
    caveat: str = "Graph proximity is never standalone proof of fraud."
    error: str | None = None


class PolicyCitationItem(BaseModel):
    chunk_id: str | None = None
    doc_id: str | None = None
    document_name: str | None = None
    heading: str | None = None
    category: str | None = None
    doc_type: str | None = None
    source: str | None = None
    filename: str | None = None
    score: float = 0.0
    passage: str = ""
    is_educational_example: bool = True


class PolicyResearchOutput(BaseModel):
    query: str
    backend_mode: str = "uninitialized"
    has_relevant_context: bool = False
    results: list[PolicyCitationItem] = Field(default_factory=list)
    note: str = ""
    error: str | None = None


class InvestigationReportOutput(BaseModel):
    summary: str
    supporting_evidence: list[str] = Field(default_factory=list)
    contradictory_evidence: list[str] = Field(default_factory=list)
    recommended_next_steps: list[str] = Field(default_factory=list)
    uncertainty_notes: str = ""
    llm_mode: str = "deterministic_offline"
    grounding_warnings: list[str] = Field(default_factory=list)
