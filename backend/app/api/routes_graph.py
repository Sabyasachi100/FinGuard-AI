"""Graph intelligence API routes powered by NetworkX."""

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from app.database.session import get_db
from app.graph.engine import get_graph_engine

router = APIRouter(prefix="/api/graph", tags=["graph"])


@router.get("/overview")
def graph_overview(db: Session = Depends(get_db)):
    engine = get_graph_engine()
    if not engine.is_built:
        engine.build_from_db(db)
    return engine.get_overview()


@router.get("/{transaction_id}")
def graph_for_transaction(
    transaction_id: str,
    hops: int = Query(default=2, ge=1, le=3),
    max_nodes: int = Query(default=55, ge=10, le=120),
    db: Session = Depends(get_db),
):
    engine = get_graph_engine()
    if not engine.is_built:
        engine.build_from_db(db)
    res = engine.analyze_transaction_neighborhood(transaction_id.strip(), max_hops=hops, max_nodes=max_nodes)
    if not res.get("found"):
        raise HTTPException(
            status_code=404,
            detail=f"Transaction '{transaction_id}' not found in relationship graph snapshot.",
        )
    return res
