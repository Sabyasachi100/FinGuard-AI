"""Dataset Quality Center, validated CSV upload, and Audit Log routes."""

from __future__ import annotations

import io
import json
import uuid
from typing import Optional

import pandas as pd
from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.security import get_optional_user
from app.database.session import get_db
from app.ml.preprocessing import compute_data_quality_report, validate_transaction_dataframe
from app.models.entities import AuditLog, UploadedDocument, User
from app.schemas.api_schemas import AuditLogOut
from app.services.audit import write_audit_log

router = APIRouter(prefix="/api", tags=["datasets-and-audit"])


@router.get("/datasets/quality")
def get_dataset_quality(db: Session = Depends(get_db)):
    settings = get_settings()
    summary_path = settings.resolve_path(settings.ml_artifacts_dir) / "evaluation_summary.json"
    active_report = None
    if summary_path.exists():
        data = json.loads(summary_path.read_text(encoding="utf-8"))
        active_report = data.get("quality_report")

    uploads = (
        db.query(UploadedDocument)
        .order_by(UploadedDocument.uploaded_at.desc())
        .limit(20)
        .all()
    )
    return {
        "active_dataset_report": active_report,
        "uploaded_datasets": [
            {
                "doc_id": u.doc_id,
                "filename": u.filename,
                "doc_type": u.doc_type,
                "version": u.version,
                "record_count": u.record_count,
                "file_size_bytes": u.file_size_bytes,
                "validation_status": u.validation_status,
                "quality_report": u.quality_report,
                "uploaded_by": u.uploaded_by,
                "uploaded_at": u.uploaded_at.isoformat(),
            }
            for u in uploads
        ],
    }


@router.post("/datasets/upload")
async def upload_dataset_csv(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(get_optional_user),
):
    settings = get_settings()
    filename = (file.filename or "").strip()
    if not filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only .csv files are accepted for dataset upload.",
        )

    raw_bytes = await file.read()
    max_bytes = settings.max_upload_size_mb * 1024 * 1024
    if len(raw_bytes) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds {settings.max_upload_size_mb} MB upload limit.",
        )
    if len(raw_bytes) == 0:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded CSV is empty.")

    try:
        df = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Failed to parse CSV: {exc}") from exc

    validation = validate_transaction_dataframe(df)
    version = f"upload-{uuid.uuid4().hex[:6]}"
    report = compute_data_quality_report(df, dataset_version=version)
    val_status = "valid" if validation["is_valid"] else "invalid"

    # Persist sanitized upload record (store file only if valid)
    saved_path = None
    if validation["is_valid"]:
        upload_dir = settings.resolve_path(settings.data_dir) / "raw"
        upload_dir.mkdir(parents=True, exist_ok=True)
        safe_name = f"{version}_{filename.replace('..', '').replace('/', '_').replace(chr(92), '_')}"
        saved_path = upload_dir / safe_name
        saved_path.write_bytes(raw_bytes)

    doc_id = f"DOC-{uuid.uuid4().hex[:8].upper()}"
    doc = UploadedDocument(
        doc_id=doc_id,
        filename=filename,
        doc_type="dataset_csv",
        version=version,
        record_count=int(len(df)),
        file_size_bytes=int(len(raw_bytes)),
        validation_status=val_status,
        quality_report=report,
        uploaded_by=user.email if user else "demo-session",
    )
    db.add(doc)
    db.commit()

    write_audit_log(
        db,
        action="DATASET_CSV_UPLOADED",
        resource_type="dataset",
        resource_id=doc_id,
        user=user,
        status="success" if validation["is_valid"] else "rejected",
        details={"filename": filename, "rows": len(df), "valid": validation["is_valid"]},
    )

    return {
        "doc_id": doc_id,
        "filename": filename,
        "version": version,
        "validation_status": val_status,
        "saved": saved_path is not None,
        "quality_report": report,
    }


@router.get("/audit-logs", response_model=list[AuditLogOut])
def get_audit_logs(
    action: Optional[str] = Query(default=None),
    limit: int = Query(default=50, ge=5, le=200),
    db: Session = Depends(get_db),
):
    q = db.query(AuditLog)
    if action:
        q = q.filter(AuditLog.action.ilike(f"%{action.strip()}%"))
    return q.order_by(AuditLog.created_at.desc()).limit(limit).all()
