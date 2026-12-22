#!/bin/sh
set -e

echo "=== FinGuard AI Backend Entrypoint ==="

# 1. Wait for PostgreSQL if DATABASE_URL points to postgres/postgresql
if echo "${DATABASE_URL}" | grep -qE "^postgres(ql)?(\+psycopg)?://"; then
  echo "Waiting for PostgreSQL..."
  python - <<'EOF'
import os, time, sqlalchemy
url = os.environ["DATABASE_URL"]
if url.startswith("postgres://"):
    url = "postgresql+psycopg://" + url[len("postgres://"):]
elif url.startswith("postgresql://") and "+psycopg" not in url:
    url = "postgresql+psycopg://" + url[len("postgresql://"):]
for i in range(30):
    try:
        eng = sqlalchemy.create_engine(url, pool_pre_ping=True)
        with eng.connect() as conn:
            conn.execute(sqlalchemy.text("SELECT 1"))
        print("PostgreSQL is ready!")
        break
    except Exception as exc:
        print(f"DB not ready ({i+1}/30): {exc}")
        time.sleep(2)
else:
    raise SystemExit("Timed out waiting for PostgreSQL.")
EOF
fi

# 2. Apply Alembic schema migrations
echo "Running Alembic migrations..."
(cd /app/backend && alembic upgrade head)

# 3. Train ML model bundle once if missing (persisted via /app/ml volume)
if [ ! -f /app/ml/artifacts/finguard_model_bundle.joblib ]; then
  echo "No trained model bundle found. Running scripts/train_models.py..."
  python /app/scripts/train_models.py --seed 42
fi

# 4. Build ChromaDB vector store once if missing (persisted via /app/data volume)
if [ ! -d /app/data/chromadb ] || [ -z "$(ls -A /app/data/chromadb 2>/dev/null)" ]; then
  echo "ChromaDB index missing. Running scripts/ingest_rag.py..."
  python /app/scripts/ingest_rag.py
fi

# 5. Seed demo users, model versions, scored transactions & sample investigations (idempotent)
if [ "${AUTO_SEED_DEMO:-true}" = "true" ]; then
  echo "Running idempotent database seed..."
  python /app/scripts/seed_database.py
fi

echo "Starting Uvicorn..."
exec uvicorn app.main:app --host 0.0.0.0 --port 8000 --app-dir /app/backend
