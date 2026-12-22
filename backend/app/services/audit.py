"""Audit logging service helper."""

from __future__ import annotations

from typing import Any

from sqlalchemy.orm import Session

from app.models.entities import AuditLog, User


def write_audit_log(
    db: Session,
    action: str,
    resource_type: str,
    resource_id: str | None = None,
    user: User | None = None,
    actor_email: str | None = None,
    status: str = "success",
    details: dict[str, Any] | None = None,
) -> AuditLog:
    entry = AuditLog(
        user_id=user.id if user else None,
        actor_email=(user.email if user else actor_email) or "system",
        action=action,
        resource_type=resource_type,
        resource_id=resource_id,
        status=status,
        details=details,
    )
    db.add(entry)
    db.commit()
    db.refresh(entry)
    return entry
