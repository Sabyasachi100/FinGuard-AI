"""SQLAlchemy 2.x database engine, session factory, and declarative base."""

from collections.abc import Generator

from sqlalchemy import create_engine, event
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.core.config import get_settings


class Base(DeclarativeBase):
    """Declarative base for all FinGuard AI ORM models."""


def _build_engine(database_url: str):
    if database_url.startswith("sqlite"):
        eng = create_engine(
            database_url,
            connect_args={"check_same_thread": False},
            pool_pre_ping=True,
        )

        @event.listens_for(eng, "connect")
        def _set_sqlite_pragma(dbapi_connection, _connection_record):
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.close()

        return eng

    return create_engine(
        database_url,
        pool_pre_ping=True,
        pool_size=10,
        max_overflow=20,
    )


def _normalize_db_url(raw_url: str) -> str:
    if raw_url.startswith("sqlite:///./"):
        from app.core.config import REPO_ROOT

        rel = raw_url[len("sqlite:///./"):]
        return f"sqlite:///{(REPO_ROOT / rel).resolve().as_posix()}"
    # Normalize managed cloud Postgres URLs (Render, Railway, Neon, Supabase) to psycopg v3
    if raw_url.startswith("postgres://"):
        return "postgresql+psycopg://" + raw_url[len("postgres://"):]
    if raw_url.startswith("postgresql://") and "+psycopg" not in raw_url:
        return "postgresql+psycopg://" + raw_url[len("postgresql://"):]
    return raw_url


settings = get_settings()
engine = _build_engine(_normalize_db_url(settings.database_url))
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db_schema() -> None:
    """Create tables if missing (used by local bootstrap/tests; production uses Alembic)."""
    import app.models.entities  # noqa: F401

    Base.metadata.create_all(bind=engine)
