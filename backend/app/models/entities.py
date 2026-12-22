"""SQLAlchemy ORM models for all 13 FinGuard AI tables."""

from datetime import datetime, timezone

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    JSON,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.session import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True, nullable=False)
    full_name: Mapped[str] = mapped_column(String(120), nullable=False)
    role: Mapped[str] = mapped_column(String(32), default="analyst", nullable=False)  # admin | analyst | viewer
    hashed_password: Mapped[str] = mapped_column(String(255), nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    investigations: Mapped[list["Investigation"]] = relationship(back_populates="assigned_user")
    audit_logs: Mapped[list["AuditLog"]] = relationship(back_populates="user")


class Account(Base):
    __tablename__ = "accounts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    account_id: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    account_type: Mapped[str] = mapped_column(String(32), default="CUSTOMER", nullable=False)
    home_location: Mapped[str | None] = mapped_column(String(80), nullable=True)
    total_sent_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    total_received_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    total_sent_amount: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    avg_tx_amount: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    is_synthetic_demo: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    first_seen_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_seen_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)


class Merchant(Base):
    __tablename__ = "merchants"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    merchant_id: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    category: Mapped[str] = mapped_column(String(64), default="GENERAL_RETAIL", nullable=False)
    location: Mapped[str | None] = mapped_column(String(80), nullable=True)
    transaction_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    total_volume: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    avg_amount: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    is_synthetic_demo: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)


class Transaction(Base):
    __tablename__ = "transactions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    transaction_id: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    step: Mapped[int] = mapped_column(Integer, index=True, nullable=False)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True, nullable=False)
    tx_type: Mapped[str] = mapped_column(String(32), index=True, nullable=False)
    amount: Mapped[float] = mapped_column(Float, index=True, nullable=False)

    origin_account_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("accounts.account_id"), index=True, nullable=False
    )
    dest_account_id: Mapped[str | None] = mapped_column(String(64), index=True, nullable=True)
    merchant_id: Mapped[str | None] = mapped_column(
        String(64), ForeignKey("merchants.merchant_id"), index=True, nullable=True
    )

    oldbalance_org: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    newbalance_orig: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    oldbalance_dest: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    newbalance_dest: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)

    # Clearly flagged synthetic demo enrichment fields (absent in raw PaySim)
    location: Mapped[str | None] = mapped_column(String(80), nullable=True)
    device_id: Mapped[str | None] = mapped_column(String(64), index=True, nullable=True)
    ip_address: Mapped[str | None] = mapped_column(String(64), index=True, nullable=True)
    is_synthetic_enrichment: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)

    # Ground-truth label when available (synthetic or PaySim)
    is_fraud_label: Mapped[int | None] = mapped_column(Integer, index=True, nullable=True)
    is_flagged_fraud_rule: Mapped[int | None] = mapped_column(Integer, nullable=True)
    dataset_split: Mapped[str] = mapped_column(String(16), default="test", index=True, nullable=False)
    dataset_version: Mapped[str] = mapped_column(String(64), default="synthetic-v1", nullable=False)
    fraud_pattern: Mapped[str | None] = mapped_column(String(64), nullable=True)

    # Denormalized latest risk snapshot for fast filtering/sorting
    latest_fraud_prob: Mapped[float | None] = mapped_column(Float, index=True, nullable=True)
    latest_anomaly_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    latest_risk_score: Mapped[float | None] = mapped_column(Float, index=True, nullable=True)
    latest_risk_level: Mapped[str] = mapped_column(String(16), default="LOW", index=True, nullable=False)
    investigation_status: Mapped[str] = mapped_column(String(32), default="NONE", index=True, nullable=False)

    extracted_features: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    predictions: Mapped[list["ModelPrediction"]] = relationship(
        back_populates="transaction", cascade="all, delete-orphan"
    )
    anomaly_results: Mapped[list["AnomalyResult"]] = relationship(
        back_populates="transaction", cascade="all, delete-orphan"
    )
    investigations: Mapped[list["Investigation"]] = relationship(
        back_populates="transaction", cascade="all, delete-orphan"
    )

    __table_args__ = (
        Index("ix_tx_risk_ts", "latest_risk_level", "timestamp"),
        Index("ix_tx_origin_step", "origin_account_id", "step"),
    )


class ModelVersion(Base):
    __tablename__ = "model_versions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    version_tag: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    model_name: Mapped[str] = mapped_column(String(64), nullable=False)
    algorithm: Mapped[str] = mapped_column(String(64), nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=False, index=True, nullable=False)
    is_calibrated: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    calibration_method: Mapped[str | None] = mapped_column(String(32), nullable=True)
    decision_threshold: Mapped[float] = mapped_column(Float, default=0.5, nullable=False)
    dataset_version: Mapped[str] = mapped_column(String(64), nullable=False)
    feature_names: Mapped[list | None] = mapped_column(JSON, nullable=True)
    hyperparameters: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    artifact_path: Mapped[str] = mapped_column(String(255), nullable=False)
    mlflow_run_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    evaluation_runs: Mapped[list["EvaluationRun"]] = relationship(back_populates="model_version")
    predictions: Mapped[list["ModelPrediction"]] = relationship(back_populates="model_version")


class EvaluationRun(Base):
    __tablename__ = "evaluation_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    model_version_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("model_versions.id", ondelete="CASCADE"), index=True, nullable=False
    )
    split_name: Mapped[str] = mapped_column(String(32), default="test", nullable=False)
    sample_count: Mapped[int] = mapped_column(Integer, nullable=False)
    positive_count: Mapped[int] = mapped_column(Integer, nullable=False)
    threshold: Mapped[float] = mapped_column(Float, nullable=False)

    precision: Mapped[float] = mapped_column(Float, nullable=False)
    recall: Mapped[float] = mapped_column(Float, nullable=False)
    f1_score: Mapped[float] = mapped_column(Float, nullable=False)
    roc_auc: Mapped[float] = mapped_column(Float, nullable=False)
    pr_auc: Mapped[float] = mapped_column(Float, nullable=False)
    brier_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    false_positive_rate: Mapped[float] = mapped_column(Float, nullable=False)
    false_negative_rate: Mapped[float] = mapped_column(Float, nullable=False)
    inference_latency_ms: Mapped[float] = mapped_column(Float, nullable=False)

    confusion_matrix: Mapped[dict] = mapped_column(JSON, nullable=False)
    roc_curve: Mapped[list | None] = mapped_column(JSON, nullable=True)
    pr_curve: Mapped[list | None] = mapped_column(JSON, nullable=True)
    feature_importance: Mapped[list | None] = mapped_column(JSON, nullable=True)
    mlflow_run_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    evaluated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    model_version: Mapped["ModelVersion"] = relationship(back_populates="evaluation_runs")


class ModelPrediction(Base):
    __tablename__ = "model_predictions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    transaction_ref_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("transactions.id", ondelete="CASCADE"), index=True, nullable=False
    )
    model_version_id: Mapped[int | None] = mapped_column(
        Integer, ForeignKey("model_versions.id"), nullable=True
    )
    model_version_tag: Mapped[str] = mapped_column(String(64), nullable=False)
    fraud_probability: Mapped[float] = mapped_column(Float, nullable=False)
    predicted_class: Mapped[int] = mapped_column(Integer, nullable=False)
    decision_threshold: Mapped[float] = mapped_column(Float, nullable=False)
    risk_category: Mapped[str] = mapped_column(String(16), nullable=False)
    composite_risk_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    top_contributions: Mapped[list | None] = mapped_column(JSON, nullable=True)
    explanation_method: Mapped[str] = mapped_column(String(64), default="shap", nullable=False)
    latency_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    predicted_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    transaction: Mapped["Transaction"] = relationship(back_populates="predictions")
    model_version: Mapped["ModelVersion | None"] = relationship(back_populates="predictions")


class AnomalyResult(Base):
    __tablename__ = "anomaly_results"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    transaction_ref_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("transactions.id", ondelete="CASCADE"), index=True, nullable=False
    )
    detector_name: Mapped[str] = mapped_column(String(64), default="isolation_forest", nullable=False)
    raw_decision_score: Mapped[float] = mapped_column(Float, nullable=False)
    normalized_anomaly_score: Mapped[float] = mapped_column(Float, nullable=False)
    is_anomaly: Mapped[bool] = mapped_column(Boolean, nullable=False)
    classification: Mapped[str] = mapped_column(String(32), nullable=False)  # Normal | Unusual | Highly Unusual
    contributing_signals: Mapped[list | None] = mapped_column(JSON, nullable=True)
    evaluated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    transaction: Mapped["Transaction"] = relationship(back_populates="anomaly_results")


class Investigation(Base):
    __tablename__ = "investigations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    investigation_id: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    transaction_ref_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("transactions.id", ondelete="CASCADE"), index=True, nullable=False
    )
    assigned_user_id: Mapped[int | None] = mapped_column(
        Integer, ForeignKey("users.id"), nullable=True
    )
    status: Mapped[str] = mapped_column(
        String(32), default="Pending", index=True, nullable=False
    )  # Pending | Under Review | Escalated | Resolved | False Positive

    fraud_probability: Mapped[float | None] = mapped_column(Float, nullable=True)
    anomaly_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    behavioral_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    graph_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    composite_risk_score: Mapped[float] = mapped_column(Float, nullable=False)
    risk_category: Mapped[str] = mapped_column(String(16), nullable=False)
    uncertainty_level: Mapped[str] = mapped_column(String(16), default="LOW", nullable=False)
    missing_signals: Mapped[list | None] = mapped_column(JSON, nullable=True)

    llm_mode: Mapped[str] = mapped_column(String(64), default="deterministic_offline", nullable=False)
    summary: Mapped[str] = mapped_column(Text, nullable=False)
    supporting_evidence: Mapped[list | None] = mapped_column(JSON, nullable=True)
    contradictory_evidence: Mapped[list | None] = mapped_column(JSON, nullable=True)
    recommended_next_steps: Mapped[list | None] = mapped_column(JSON, nullable=True)
    uncertainty_notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    reviewer_notes: Mapped[str | None] = mapped_column(Text, nullable=True)

    risk_breakdown: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    behavioral_findings: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    graph_findings: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    policy_citations: Mapped[list | None] = mapped_column(JSON, nullable=True)
    workflow_trace: Mapped[list | None] = mapped_column(JSON, nullable=True)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False
    )

    transaction: Mapped["Transaction"] = relationship(back_populates="investigations")
    assigned_user: Mapped["User | None"] = relationship(back_populates="investigations")
    evidence_items: Mapped[list["InvestigationEvidence"]] = relationship(
        back_populates="investigation", cascade="all, delete-orphan"
    )
    agent_logs: Mapped[list["AgentExecutionLog"]] = relationship(
        back_populates="investigation", cascade="all, delete-orphan"
    )


class InvestigationEvidence(Base):
    __tablename__ = "investigation_evidence"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    investigation_ref_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("investigations.id", ondelete="CASCADE"), index=True, nullable=False
    )
    source_agent: Mapped[str] = mapped_column(String(64), nullable=False)
    evidence_type: Mapped[str] = mapped_column(String(32), nullable=False)  # ml | anomaly | behavioral | graph | policy
    stance: Mapped[str] = mapped_column(String(24), default="supporting", nullable=False)  # supporting | contradictory | neutral
    title: Mapped[str] = mapped_column(String(200), nullable=False)
    detail: Mapped[str] = mapped_column(Text, nullable=False)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    reference_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    payload: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    investigation: Mapped["Investigation"] = relationship(back_populates="evidence_items")


class AgentExecutionLog(Base):
    __tablename__ = "agent_execution_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    investigation_ref_id: Mapped[int | None] = mapped_column(
        Integer, ForeignKey("investigations.id", ondelete="CASCADE"), index=True, nullable=True
    )
    run_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    agent_name: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(24), nullable=False)  # success | partial | error | skipped
    duration_ms: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    attempt: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    tool_calls: Mapped[list | None] = mapped_column(JSON, nullable=True)
    output_summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    executed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    investigation: Mapped["Investigation | None"] = relationship(back_populates="agent_logs")


class UploadedDocument(Base):
    __tablename__ = "uploaded_documents"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    doc_id: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    doc_type: Mapped[str] = mapped_column(String(32), default="dataset_csv", nullable=False)  # dataset_csv | policy_doc
    version: Mapped[str] = mapped_column(String(64), nullable=False)
    record_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    file_size_bytes: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    validation_status: Mapped[str] = mapped_column(String(24), default="valid", nullable=False)
    quality_report: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    uploaded_by: Mapped[str | None] = mapped_column(String(120), nullable=True)
    uploaded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    __table_args__ = (UniqueConstraint("filename", "version", name="uq_uploaded_doc_ver"),)


class AuditLog(Base):
    __tablename__ = "audit_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int | None] = mapped_column(Integer, ForeignKey("users.id"), nullable=True)
    actor_email: Mapped[str] = mapped_column(String(255), default="system", nullable=False)
    action: Mapped[str] = mapped_column(String(80), index=True, nullable=False)
    resource_type: Mapped[str] = mapped_column(String(64), nullable=False)
    resource_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    status: Mapped[str] = mapped_column(String(24), default="success", nullable=False)
    details: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True, nullable=False)

    user: Mapped["User | None"] = relationship(back_populates="audit_logs")
