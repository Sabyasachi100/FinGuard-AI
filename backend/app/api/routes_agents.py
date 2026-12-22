"""LangGraph multi-agent investigation, AI chat, and RAG policy retrieval routes."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from app.agents.chat_agent import run_chat_query
from app.agents.workflow import run_and_persist_investigation
from app.api.routes_investigations import _serialize_investigation_detail
from app.core.security import get_optional_user
from app.database.session import get_db
from app.models.entities import User
from app.rag.pipeline import get_rag_pipeline
from app.schemas.api_schemas import AgentChatRequest, AgentInvestigateRequest
from app.services.audit import write_audit_log

router = APIRouter(prefix="/api", tags=["agents-and-rag"])


@router.post("/agent/investigate")
def agent_investigate(
    payload: AgentInvestigateRequest,
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(get_optional_user),
):
    try:
        inv = run_and_persist_investigation(
            db,
            transaction_id=payload.transaction_id.strip(),
            assigned_user_id=user.id if user else None,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    write_audit_log(
        db,
        action="AGENT_WORKFLOW_EXECUTED",
        resource_type="investigation",
        resource_id=inv.investigation_id,
        user=user,
        details={"transaction_id": payload.transaction_id, "llm_mode": inv.llm_mode},
    )
    return _serialize_investigation_detail(inv, db)


@router.post("/agent/chat")
def agent_chat(
    payload: AgentChatRequest,
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(get_optional_user),
):
    response = run_chat_query(
        db,
        message=payload.message,
        focus_transaction_id=payload.focus_transaction_id,
    )
    write_audit_log(
        db,
        action="AGENT_CHAT_QUERY",
        resource_type="chat",
        resource_id=payload.focus_transaction_id,
        user=user,
        details={"llm_mode": response["llm_mode"], "tools": len(response["tools_invoked"])},
    )
    return response


@router.get("/rag/search")
def rag_search(
    query: str = Query(min_length=2, max_length=500),
    top_k: int = Query(default=4, ge=1, le=10),
    category: Optional[str] = Query(default=None),
    risk_level: Optional[str] = Query(default=None),
):
    rag = get_rag_pipeline()
    return rag.retrieve(query=query, top_k=top_k, category=category, risk_level=risk_level)
