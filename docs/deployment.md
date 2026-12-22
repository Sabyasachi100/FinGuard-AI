# Deploying FinGuard AI via Docker Compose (Option 2 — VPS)

This guide deploys **PostgreSQL + FastAPI (ML/RAG/LangGraph) + Next.js 15 + optional Caddy HTTPS** on a single Linux server.

> **Recommended Server Specs**: Ubuntu 22.04/24.04 LTS, **2+ vCPU, 4 GB RAM, 25+ GB disk** (because `torch` + `sentence-transformers` `all-MiniLM-L6-v2` + PostgreSQL run together).

---

## 1. Install Docker on the VPS

```bash
sudo apt update && sudo apt install -y ca-certificates curl git
curl -fsSL https://get.docker.com | sudo sh
sudo usermod -aG docker $USER
newgrp docker
docker --version && docker compose version
```

---

## 2. Clone Repository & Configure `.env`

```bash
git clone https://github.com/Sabyasachi100/FinGuard-AI.git
cd FinGuard-AI
cp .env.example .env
```

Generate a strong JWT secret:
```bash
openssl rand -hex 32
```

Edit `.env` (`nano .env`) with your server IP or domain:
```env
ENVIRONMENT=production
SECRET_KEY=<paste-openssl-hex-secret>
POSTGRES_DB=finguard
POSTGRES_USER=finguard
POSTGRES_PASSWORD=<strong-random-db-password>

# If accessing by IP (no domain yet):
CORS_ORIGINS=http://<YOUR_SERVER_IP>:3000
NEXT_PUBLIC_API_URL=http://<YOUR_SERVER_IP>:8000

# Optional: set a real Gemini key, or leave blank for deterministic_offline mode
LLM_PROVIDER=gemini
GEMINI_API_KEY=
GEMINI_MODEL=gemini-2.5-flash

# Optional domain for automatic HTTPS via Caddy profile
APP_DOMAIN=finguard.yourdomain.com
```

> **Note**: If using a domain + Caddy HTTPS, set:
> ```env
> CORS_ORIGINS=https://finguard.yourdomain.com
> NEXT_PUBLIC_API_URL=https://finguard.yourdomain.com
> ```
> Because `NEXT_PUBLIC_API_URL` is baked into the Next.js bundle at build time, rebuild the frontend whenever you change it (`docker compose build frontend && docker compose up -d frontend`).

---

## 3. Open Firewall Ports

```bash
sudo ufw allow OpenSSH
sudo ufw allow 80/tcp
sudo ufw allow 443/tcp
# Only open 3000/8000 if accessing directly by IP without Caddy:
sudo ufw allow 3000/tcp
sudo ufw allow 8000/tcp
sudo ufw enable
```

---

## 4. Build & Launch (Auto-Bootstrapped)

On first startup, the backend entrypoint (`docker/backend-entrypoint.sh`) **automatically**:
1. Waits for PostgreSQL to accept connections.
2. Runs `alembic upgrade head` (creates all 13 tables).
3. Trains & calibrates the ML bundle (`scripts/train_models.py --seed 42`) if missing.
4. Indexes the RAG knowledge base into ChromaDB (`scripts/ingest_rag.py`) if missing.
5. Seeds demo accounts, scored transactions, and sample investigations idempotently (`scripts/seed_database.py`).

Launch without HTTPS proxy (IP mode):
```bash
docker compose up -d --build
```

Launch **with** automatic HTTPS reverse proxy (requires DNS `A` record pointing `APP_DOMAIN` to your VPS IP):
```bash
docker compose --profile https up -d --build
```

---

## 5. Monitor Startup & Verify Health

First boot takes ~3–5 minutes (image build + ML training + embedding download). Watch logs:
```bash
docker compose logs -f backend
```

Verify health:
```bash
curl http://localhost:8000/api/health
```
Expect `"status": "healthy"` and `"dialect": "postgresql"`.

---

## 6. Updating, Restarting & Backups

```bash
# Pull latest changes and rebuild
git pull
docker compose up -d --build

# Backup PostgreSQL database
docker compose exec postgres pg_dump -U finguard finguard > finguard_backup.sql

# View running status
docker compose ps
```

---

## Security Reminder
- This is an **independent educational prototype** using synthetic data — never upload real customer payment records or card numbers.
- Never commit `.env` to Git.
- Rotate `SECRET_KEY` and `POSTGRES_PASSWORD` before exposing publicly, and consider restricting mutating endpoints (`PATCH /api/investigations/*/status`, `POST /api/datasets/upload`) with `Depends(get_current_user)` for public deployments.
