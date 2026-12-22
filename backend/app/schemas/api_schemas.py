"""Pydantic request/response schemas for FinGuard AI REST APIs."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, EmailStr, Field


# --- Auth ---
class LoginRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=4, max_length=128)


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: "UserSummary"


class UserSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    email: str
    full_name: str
    role: str


# --- Transactions & Predictions ---
class TransactionPredictRequest(BaseModel):
    transaction_id: str | None = None
    step: int = Field(default=1, ge=1, le=10000)
    timestamp: str | None = None
    tx_type: Literal["PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT"] = Field(alias="type", default="TRANSFER")
    amount: float = Field(ge=0.0, le=50_000_000.0)
    nameOrig: str = Field(min_length=2, max_length=64)
    oldbalanceOrg: float = Field(ge=0.0)
    newbalanceOrig: float = Field(ge=0.0)
    nameDest: str = Field(min_length=2, max_length=64)
    oldbalanceDest: float = Field(ge=0.0, default=0.0)
    newbalanceDest: float = Field(ge=0.0, default=0.0)
    model_config = ConfigDict(populate_by_name=True)


class BatchPredictRequest(BaseModel):
    transactions: list[TransactionPredictRequest] = Field(min_length=1, max_length=500)


class ThresholdSimulateRequest(BaseModel):
    threshold: float = Field(ge=0.01, le=0.99)


# --- Investigations & Agents ---
class CreateInvestigationRequest(BaseModel):
    transaction_id: str = Field(min_length=3, max_length=64)
    run_agent_workflow: bool = True


class UpdateInvestigationStatusRequest(BaseModel):
    status: Literal["Pending", "Under Review", "Escalated", "Resolved", "False Positive"]
    reviewer_notes: str | None = Field(default=None, max_length=3000)


class AgentInvestigateRequest(BaseModel):
    transaction_id: str = Field(min_length=3, max_length=64)


class AgentChatRequest(BaseModel):
    message: str = Field(min_length=2, max_length=2000)
    focus_transaction_id: str | None = None


class RAGSearchRequest(BaseModel):
    query: str = Field(min_length=2, max_length=500)
    top_k: int = Field(default=4, ge=1, le=10)
    category: str | None = None
    risk_level: str | None = None


# --- Generic ORM serializer helpers ---
class AuditLogOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    actor_email: str
    action: str
    resource_type: str
    resource_id: str | None
    status: str
    details: dict[str, Any] | None
    created_at: datetime
