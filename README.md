# FinGuard AI — Agentic Financial Intelligence, Fraud Detection & Risk Management Platform

> **Educational & Research Prototype Disclaimer**  
> FinGuard AI is an independent portfolio and research prototype. It is **not** affiliated with PayPal or any financial institution, does **not** connect to real payment networks, and uses strictly synthetic demonstration data. All fraud alerts require **human-in-the-loop review** — zero automated account actions are ever executed.

---

## Overview

FinGuard AI combines **traditional supervised/unsupervised machine learning** with **modern agentic AI, RAG, and graph intelligence** in a modular full-stack fintech risk platform:

- **Supervised ML Pipeline** (`XGBoost`, `Random Forest + SMOTE`, `Logistic Regression`) with **leak-free chronological splitting**, causal historical feature engineering, **Platt sigmoid probability calibration**, validation-set **threshold optimization**, and **held-out test evaluation**.
- **Independent Anomaly Detection** (`Isolation Forest`) kept strictly separate from supervised fraud classification.
- **Explainable AI (`SHAP`)** providing both global feature importance and local per-transaction positive/negative attributions (explicitly framed as statistical correlation, not causation).
- **Graph Intelligence (`NetworkX`)** modeling accounts, merchants, transactions, and clearly tagged synthetic demo `device_id` / `ip_address` entities with degree centrality, community detection, multi-hop pass-through detection, and shared-entity inspection.
- **Retrieval-Augmented Generation (`ChromaDB` + `SentenceTransformers`)** indexing synthetic educational investigation playbooks, typologies, scoring methodology, escalation SOPs, and Responsible AI guidelines with metadata filtering, similarity cutoffs, and citations.
- **Multi-Agent Workflow (`LangGraph`)** orchestrating 5 specialized agents (`Transaction Validation` → `Fraud Analysis` → parallel `Behavioral`, `Graph`, and `Policy Research` → `Evidence Aggregation` → `Investigation Report` → `Human Review Gate`) with typed state, retries, execution logs, and DB persistence.
- **LLM Provider Abstraction** supporting **Google Gemini API** (`GEMINI_API_KEY`) alongside an honest, clearly labeled **`deterministic_offline`** synthesis engine when no API key is configured.
- **Monitoring & MLOps** integrating **MLflow** (SQLite backend) and **PSI / KS data drift monitoring**.
- **Enterprise Fintech UI** (`Next.js 15 App Router`, `TypeScript`, `Tailwind CSS`, `Recharts`, `TanStack Query`) with Dark Navy & Light themes and zero hardcoded metrics.

---

## Measured Evaluation Results (Held-Out Chronological Test Split)

Generated with `scripts/train_models.py --seed 42` on the reproducible synthetic PaySim-compatible dataset (`12,112` records, `444` fraud events / `3.67%` fraud rate, chronological `70% / 15% / 15%` split, `TimeSeriesSplit` hyperparameter tuning, `isotonic`/`sigmoid` validation calibration selection, MLflow SQLite tracking):

| Model | CV PR-AUC | Test PR-AUC | ROC-AUC | Precision | Recall | F1-Score | Log-Loss | Brier | Tuned Thr | Calibrator | Latency (ms/tx) |
|-------|-----------|-------------|---------|-----------|--------|----------|----------|-------|-----------|------------|-----------------|
| **XGBoost [ACTIVE]** | 0.9579 | **0.9135** | 0.9716 | **0.9483** | **0.8594** | **0.9016** | **0.04126** | **0.00627** | 0.275 | `isotonic` | 0.0042 |
| Logistic Regression | 0.8624 | 0.8590 | **0.9843** | 0.8571 | 0.8438 | 0.8504 | 0.04938 | 0.00841 | 0.275 | `isotonic` | **0.0017** |
| Random Forest (SMOTE) | 0.9281 | 0.8442 | 0.9683 | 0.9423 | 0.7656 | 0.8448 | 0.06273 | 0.00844 | 0.350 | `isotonic` | 0.0426 |

> Notice why **PR-AUC** (not accuracy or ROC-AUC alone) drives model selection: Logistic Regression achieves the highest ROC-AUC (`0.9843`), yet XGBoost delivers superior Precision-Recall balance (`PR-AUC 0.9135`, `F1 0.9016`) and calibration (`Brier 0.00627`). Full details live in `ml/evaluation/model_comparison_report.md`. All synthetic benchmarks demonstrate pipeline validity — they do **not** represent expected real-world payment network performance.

---

## Architecture & Project Structure

See [docs/architecture.md](docs/architecture.md), [docs/methodology.md](docs/methodology.md), [docs/api.md](docs/api.md), and [docs/model_card.md](docs/model_card.md).

```text
Fintech AI/
├── frontend/              # Next.js 15 App Router, TS, Tailwind, Recharts, Vitest
├── backend/
│   ├── app/
│   │   ├── api/           # FastAPI REST routers (auth, dashboard, tx, investigations, agents, graph, models, datasets)
│   │   ├── core/          # Config, secret-redacting logging, JWT + bcrypt RBAC
│   │   ├── database/      # SQLAlchemy 2.x engine & session
│   │   ├── models/        # 13 ORM tables
│   │   ├── schemas/       # Pydantic v2 validation schemas
│   │   ├── ml/            # Synthetic generator, preprocessing, causal features, Anomaly, SHAP, trainer, predictor
│   │   ├── graph/         # NetworkX heterogeneous relationship engine
│   │   ├── rag/           # ChromaDB + SentenceTransformers policy RAG pipeline
│   │   ├── agents/        # LLM abstraction, validated tools, LangGraph StateGraph workflow, chat copilot
│   │   ├── monitoring/    # MLflow tracking & PSI/KS drift monitoring
│   │   └── services/      # Composite risk scoring & audit logging
│   ├── alembic/           # Database migrations
│   └── tests/             # Pytest unit & integration tests
├── data/                  # raw/ (optional PaySim CSV), sample/, chromadb/
├── knowledge_base/        # Synthetic educational investigation playbooks & SOPs
├── ml/                    # Persisted model bundle, evaluation JSON, MLflow SQLite DB
├── scripts/               # Data gen, training, RAG ingestion, DB seeding CLIs
└── docker/                # Backend & frontend Dockerfiles + docker-compose.yml
```

---

## Frontend Modules

1. **Executive Overview (`/`)** — Live KPIs, daily volume vs flagged trend, risk distribution, model health, recent suspicious transactions, date/risk/type filters.
2. **Transaction Intelligence (`/transactions` & `/transactions/[id]`)** — Search, sort, paginate, filter; detail view with raw fields, engineered feature vector, ML probability, local **SHAP waterfall bar chart**, Isolation Forest signals, related account activity, and 1-click **Run Multi-Agent Investigation**.
3. **Fraud Investigation Center (`/investigations`)** — Case queue + full evidence workspace (4-signal composite breakdown, supporting vs contradictory evidence, graph findings, RAG policy citations, LangGraph execution timeline, human-review status controls).
4. **AI Investigation Assistant (`/assistant`)** — Tool-grounded conversational copilot displaying invoked tools, RAG citation chips, and active LLM mode.
5. **Transaction Network Graph (`/graph`)** — Interactive SVG radial graph across accounts, merchants, transactions, and toggleable synthetic device/IP nodes with hop controls and entity inspector.
6. **Model Performance Center (`/models`)** — Multi-model comparison, ROC & PR curves, **live threshold tuning slider**, confusion matrix, global SHAP importance, and PSI data drift monitor.
7. **Dataset Quality & Audit Center (`/datasets`)** — Schema checks, missing/duplicate audit, type & amount histograms, validated CSV upload (15 MB cap), and audit log viewer.

---

## Quick Start (Local Development)

### 1. Environment Variables
```bash
cp .env.example .env
```
- Optional live LLM: set `GEMINI_API_KEY="your-key"` in `.env`. Without it, FinGuard AI runs cleanly in `deterministic_offline` mode and explicitly discloses it in the UI.
- Database: set `DATABASE_URL` to PostgreSQL (`postgresql+psycopg://finguard:finguard_dev@localhost:5432/finguard`) or SQLite for quick standalone local testing (`sqlite:///./data/finguard_local.db`).

### 2. Backend Setup
```bash
python -m venv backend/.venv
# Windows:
backend\.venv\Scripts\activate
# macOS/Linux:
source backend/.venv/bin/activate

pip install -r backend/requirements.txt
```

### 3. Dataset (Optional PaySim Manual Download)
See `data/raw/README.md` for instructions to manually place Kaggle PaySim (`PS_20174392719_1491204439457_log.csv`) into `data/raw/`. Otherwise FinGuard AI generates its reproducible synthetic PaySim-compatible dataset automatically.

### 4. Generate Data, Train Models, Index RAG & Seed DB
```bash
python scripts/generate_synthetic_data.py --rows 12000 --seed 42
python scripts/train_models.py --seed 42
python scripts/ingest_rag.py

# Run Alembic migration (from backend/)
cd backend && alembic upgrade head && cd ..

python scripts/seed_database.py
```

### 5. Start Backend & Frontend
```bash
# Terminal 1 — FastAPI Backend
cd backend
uvicorn app.main:app --reload --port 8000

# Terminal 2 — Next.js Frontend
cd frontend
npm install
npm run dev
```
- Dashboard: `http://localhost:3000`
- FastAPI OpenAPI Docs: `http://localhost:8000/docs`

### 6. Demo Accounts (Educational Only)
| Email | Password | Role |
|-------|----------|------|
| `analyst@finguard.demo` | `FinGuardDemo123!` | `analyst` |
| `admin@finguard.demo` | `FinGuardAdmin123!` | `admin` |
| `viewer@finguard.demo` | `FinGuardView123!` | `viewer` |

### 7. Docker Compose (PostgreSQL + Backend + Frontend)
```bash
docker compose up --build
```
Then run seeding once inside the backend container:
```bash
docker compose exec backend python /app/scripts/train_models.py --seed 42
docker compose exec backend python /app/scripts/ingest_rag.py
docker compose exec backend python /app/scripts/seed_database.py
```

---

## Testing
```bash
# Backend pytest suite
backend\.venv\Scripts\python.exe -m pytest backend/tests/test_finguard.py -v

# Frontend TypeScript, Vitest & production build
cd frontend
npx tsc --noEmit
npm test
npm run build
```

---

## Troubleshooting
- **MLflow tracking error with `file:` URI**: MLflow 3.x deprecates filesystem tracking stores. Use `MLFLOW_TRACKING_URI="sqlite:///./ml/mlflow.db"`.
- **PostgreSQL port 5432 not reachable**: Ensure PostgreSQL is running locally (`docker compose up postgres`) or switch `DATABASE_URL` in `.env` to `sqlite:///./data/finguard_local.db` for standalone local exploration.
- **No `GEMINI_API_KEY` set**: This is expected in offline demo mode — the header badge accurately shows `Offline Deterministic Agent`.
- **ChromaDB / SentenceTransformers offline**: If Hugging Face is unreachable on first run, `PolicyRAGPipeline` explicitly falls back to `tfidf_lexical_fallback` and surfaces that backend label in API responses.
