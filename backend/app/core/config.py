"""Core application configuration using Pydantic BaseSettings."""

from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


# Resolve repository root relative to backend/app/core/config.py
REPO_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(REPO_ROOT / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_name: str = "FinGuard AI"
    app_version: str = "1.0.0"
    environment: str = "development"
    debug: bool = False

    # Security
    secret_key: str = Field(
        default="finguard-local-dev-secret-change-in-production-9f8a7c6b",
        description="JWT signing secret. Override via SECRET_KEY env var.",
    )
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 480

    # Database
    database_url: str = Field(
        default="postgresql+psycopg://finguard:finguard_dev@localhost:5432/finguard",
        description="SQLAlchemy database URL (PostgreSQL primary).",
    )

    # CORS
    cors_origins: str = "http://localhost:3000,http://127.0.0.1:3000"

    # LLM Provider Abstraction
    llm_provider: str = "gemini"  # "gemini" | "mock"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"

    # Paths
    data_dir: str = str(REPO_ROOT / "data")
    ml_artifacts_dir: str = str(REPO_ROOT / "ml" / "artifacts")
    mlflow_tracking_uri: str = f"sqlite:///{(REPO_ROOT / 'ml' / 'mlflow.db').as_posix()}"
    chroma_persist_dir: str = str(REPO_ROOT / "data" / "chromadb")
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    knowledge_base_dir: str = str(REPO_ROOT / "knowledge_base" / "documents")

    # Configurable transparent risk aggregation weights (heuristic triage index)
    risk_weight_ml: float = 0.50
    risk_weight_anomaly: float = 0.20
    risk_weight_behavioral: float = 0.15
    risk_weight_graph: float = 0.15
    risk_threshold_medium: float = 0.35
    risk_threshold_high: float = 0.70

    # Rate limits / uploads
    rate_limit_default: str = "120/minute"
    rate_limit_agent: str = "20/minute"
    max_upload_size_mb: int = 15

    # RAG retrieval cutoff (cosine similarity)
    rag_min_similarity: float = 0.22

    @property
    def cors_origin_list(self) -> List[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def active_llm_mode(self) -> str:
        """Return honest label for active LLM mode."""
        if self.llm_provider.lower() == "gemini" and self.gemini_api_key.strip():
            return f"gemini:{self.gemini_model}"
        return "deterministic_offline"

    @property
    def is_live_llm(self) -> bool:
        return self.llm_provider.lower() == "gemini" and bool(self.gemini_api_key.strip())

    def resolve_path(self, raw_path: str) -> Path:
        p = Path(raw_path)
        return p if p.is_absolute() else (REPO_ROOT / p).resolve()

    @property
    def normalized_risk_weights(self) -> dict[str, float]:
        raw = {
            "ml": max(0.0, self.risk_weight_ml),
            "anomaly": max(0.0, self.risk_weight_anomaly),
            "behavioral": max(0.0, self.risk_weight_behavioral),
            "graph": max(0.0, self.risk_weight_graph),
        }
        total = sum(raw.values())
        if total <= 0:
            return {"ml": 0.50, "anomaly": 0.20, "behavioral": 0.15, "graph": 0.15}
        return {k: round(v / total, 4) for k, v in raw.items()}


@lru_cache
def get_settings() -> Settings:
    return Settings()
