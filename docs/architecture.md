# FinGuard AI — System Architecture

> Independent educational and research prototype. Not affiliated with PayPal or any financial institution.

## High-Level Architecture

```mermaid
flowchart LR
  UI["Next.js 15 Dashboard (App Router, Tailwind, Recharts)"] -->|REST JSON| API["FastAPI Backend"]
  API --> DB["PostgreSQL / SQLAlchemy ORM (13 tables)"]
  API --> ML["ML Engine (XGBoost, RF+SMOTE, LR, Isolation Forest, SHAP)"]
  API --> GR["Graph Engine (NetworkX Heterogeneous Graph)"]
  API --> RAG["RAG Pipeline (ChromaDB + SentenceTransformers)"]
  API --> AG["LangGraph Multi-Agent Workflow"]
  AG --> ML
  AG --> GR
  AG --> RAG
  AG --> LLM["LLM Provider Abstraction (Gemini API / Deterministic Offline)"]
  ML --> MLF["MLflow Tracking + PSI Drift Monitor"]
```

## Multi-Agent LangGraph Topology

```mermaid
flowchart TD
  S["START"] --> V["Transaction Validation"]
  V -->|Valid| FA["Fraud Analysis Agent (ML + Anomaly + SHAP)"]
  V -->|Invalid| E["END (Error)"]
  FA --> BA["Behavioral Analysis Agent"]
  FA --> GA["Graph Investigation Agent"]
  FA --> PR["Policy Research Agent (RAG)"]
  BA --> EA["Evidence Aggregation (Composite Triage Score)"]
  GA --> EA
  PR --> EA
  EA --> RA["Investigation Report Agent (Gemini / Offline)"]
  RA --> HR["Human Review Gate (Pending — No Auto Action)"]
  HR --> END["END"]
```

## Design Principles
1. **Deterministic ML separate from LLM reasoning**: LLMs synthesize verified tool outputs; they never replace calibrated classifiers or invent evidence.
2. **Signal Separation**: Supervised fraud probability (`ml_probability`), unsupervised anomaly score (`IsolationForest`), behavioral rules, and graph indicators remain independently inspectable.
3. **Human-in-the-Loop Safety**: No automated fund holds, freezes, or closures are ever executed.
4. **Honest Fallback Transparency**: Missing API keys trigger `deterministic_offline` mode; synthetic enrichment fields (`device_id`, `ip_address`, `location`) are explicitly tagged.
