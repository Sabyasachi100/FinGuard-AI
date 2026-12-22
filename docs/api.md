# FinGuard AI — REST API Reference

Interactive OpenAPI documentation is automatically served at `http://localhost:8000/docs` when the backend is running.

| Method | Endpoint | Purpose |
|--------|----------|---------|
| GET | `/api/health` | Service, DB, ML, Graph, RAG, and LLM mode health |
| POST | `/api/auth/login` | JWT login for demo accounts (`analyst`, `admin`, `viewer`) |
| GET | `/api/dashboard/summary` | Live filtered KPIs, trends, risk distribution, model health |
| GET | `/api/transactions` | Searchable, sortable, paginated transaction explorer |
| GET | `/api/transactions/{id}` | Full record, engineered features, ML, SHAP, anomaly, history |
| POST | `/api/transactions/predict` | Single transaction scoring + local SHAP explanation |
| POST | `/api/transactions/batch-predict` | Batch scoring (up to 500 transactions) |
| GET | `/api/investigations` | Investigation queue with status/risk filtering |
| POST | `/api/investigations` | Trigger LangGraph investigation workflow & persist dossier |
| GET | `/api/investigations/{id}` | Full evidence dossier, citations, agent execution timeline |
| PATCH | `/api/investigations/{id}/status` | Human-review disposition update + audit log |
| POST | `/api/agent/investigate` | Run LangGraph multi-agent workflow directly |
| POST | `/api/agent/chat` | Tool-grounded AI investigation assistant |
| GET | `/api/rag/search` | Semantic policy retrieval with citations & similarity cutoff |
| GET | `/api/graph/overview` | Graph stats, communities, shared entities, sample high-risk nodes |
| GET | `/api/graph/{transaction_id}` | Multi-hop NetworkX ego-subgraph & structured findings |
| GET | `/api/models/metrics` | Active model held-out metrics & evaluation history |
| GET | `/api/models/comparison` | Side-by-side comparison across trained models |
| POST | `/api/models/threshold-simulate` | Live confusion matrix & metrics for custom threshold |
| GET | `/api/monitoring/drift` | PSI + KS drift report (train reference vs test window) |
| GET | `/api/datasets/quality` | Active dataset audit + upload history |
| POST | `/api/datasets/upload` | Schema-validated CSV upload (15 MB cap) |
| GET | `/api/audit-logs` | Immutable system action logs |
