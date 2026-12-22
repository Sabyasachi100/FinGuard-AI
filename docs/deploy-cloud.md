# Deploying FinGuard AI — Option 1 (Vercel + Render + Managed PostgreSQL)

Split cloud deployment for portfolio showcases:
- **Frontend**: [Vercel](https://vercel.com) (`frontend/` root directory, config in `frontend/vercel.json`)
- **Backend + PostgreSQL**: [Render](https://render.com) (`render.yaml` Blueprint, Docker runtime)

---

## Step 1 — Deploy Backend & PostgreSQL on Render

1. Sign in to [dashboard.render.com](https://dashboard.render.com).
2. Click **New → Blueprint**.
3. Connect your GitHub repo: **`Sabyasachi100/FinGuard-AI`** (`main` branch).
4. Render automatically detects **`render.yaml`**, creating:
   - `finguard-postgres` (managed PostgreSQL database)
   - `finguard-backend` (FastAPI Docker service with auto-generated `SECRET_KEY`, auto-wired `DATABASE_URL`)
   - *Note*: `backend/app/database/session.py` automatically normalizes `postgres://` / `postgresql://` URLs to `postgresql+psycopg://` for SQLAlchemy 2 + psycopg v3.
5. When prompted for `CORS_ORIGINS`, temporarily enter `http://localhost:3000` (you'll update it to your Vercel URL in Step 3). Leave `GEMINI_API_KEY` blank for `deterministic_offline` mode (or add your key for live Gemini).
6. Click **Apply**. First boot automatically runs migrations, trains the ML bundle, indexes ChromaDB, and seeds demo data.
7. Copy your live backend URL (e.g., `https://finguard-backend.onrender.com`) and verify:
   ```text
   https://finguard-backend.onrender.com/api/health
   ```

> **RAM Note**: `torch` + `sentence-transformers` (`all-MiniLM-L6-v2`) require ~1.2–2 GB RAM at runtime, so `render.yaml` uses `plan: standard` (2 GB RAM). Render's 512 MB Free tier will OOM when loading dense embeddings.

---

## Step 2 — Deploy Frontend on Vercel

1. Sign in to [vercel.com](https://vercel.com) and click **Add New → Project**.
2. Import **`Sabyasachi100/FinGuard-AI`**.
3. Set **Root Directory** to: **`frontend`**
4. Framework Preset is **Next.js** (automatically picked up from `frontend/vercel.json`).
5. Under **Environment Variables**, add:
   ```env
   NEXT_PUBLIC_API_URL=https://finguard-backend.onrender.com
   ```
   *(Replace with your real Render backend URL — no trailing slash!)*
6. Click **Deploy** and copy your Vercel URL (e.g., `https://finguard-ai.vercel.app`).

---

## Step 3 — Connect CORS Back on Render

1. Open `finguard-backend` → **Environment** in Render.
2. Update `CORS_ORIGINS` to your exact Vercel URL (comma-separated if multiple):
   ```env
   CORS_ORIGINS=https://finguard-ai.vercel.app
   ```
3. Save changes (Render restarts automatically).
4. Open your Vercel URL and confirm the sidebar shows **Backend API: Connected** and **Database: POSTGRESQL**.

---

## Alternative: Railway
Railway works identically: deploy a PostgreSQL plugin + a service from `docker/backend.Dockerfile` (context `.`), copy `DATABASE_URL` (auto-normalized to `postgresql+psycopg://`), and set `CORS_ORIGINS` + `SECRET_KEY`.
