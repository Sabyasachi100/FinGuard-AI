"""FinGuard AI — FastAPI Application Entry Point."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware
from slowapi.util import get_remote_address

from app.api import (
    routes_agents,
    routes_auth,
    routes_dashboard,
    routes_datasets,
    routes_graph,
    routes_investigations,
    routes_models,
    routes_transactions,
)
from app.core.config import get_settings
from app.core.logging_config import configure_logging
from app.database.session import SessionLocal
from app.graph.engine import get_graph_engine
from app.ml.predictor import get_prediction_service
from app.rag.pipeline import get_rag_pipeline

configure_logging()
logger = logging.getLogger("finguard.main")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings = get_settings()
    logger.info("Starting %s v%s | LLM mode: %s", settings.app_name, settings.app_version, settings.active_llm_mode)

    # Load ML model bundle if present
    pred_svc = get_prediction_service()
    pred_svc.load()

    # Build NetworkX relationship graph from DB
    try:
        with SessionLocal() as db:
            get_graph_engine().build_from_db(db)
    except Exception as exc:
        logger.warning("Graph warmup skipped (%s).", exc)

    # Initialize RAG pipeline lazily (or reuse existing ChromaDB collection)
    try:
        get_rag_pipeline().ensure_ready()
    except Exception as exc:
        logger.warning("RAG warmup skipped (%s).", exc)

    yield
    logger.info("Shutting down %s.", settings.app_name)


def create_app() -> FastAPI:
    settings = get_settings()
    limiter = Limiter(key_func=get_remote_address, default_limits=[settings.rate_limit_default])
    app = FastAPI(
        title="FinGuard AI API",
        description=(
            "Advanced Agentic Financial Intelligence, Fraud Detection & Risk Management Platform. "
            "Independent educational and research prototype — not affiliated with PayPal."
        ),
        version=settings.app_version,
        lifespan=lifespan,
    )
    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
    app.add_middleware(SlowAPIMiddleware)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def add_security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        return response

    @app.exception_handler(Exception)
    async def safe_exception_handler(_request: Request, exc: Exception):
        logger.exception("Unhandled API exception: %s", exc)
        return JSONResponse(
            status_code=500,
            content={"detail": "An internal server error occurred. Check backend logs for details."},
        )

    app.include_router(routes_auth.router)
    app.include_router(routes_dashboard.router)
    app.include_router(routes_transactions.router)
    app.include_router(routes_investigations.router)
    app.include_router(routes_agents.router)
    app.include_router(routes_graph.router)
    app.include_router(routes_models.router)
    app.include_router(routes_datasets.router)
    return app


app = create_app()
