FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential curl libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY backend/requirements.txt ./backend/requirements.txt
RUN pip install --upgrade pip && \
    pip install -r ./backend/requirements.txt

COPY backend ./backend
COPY scripts ./scripts
COPY knowledge_base ./knowledge_base
COPY data ./data
COPY ml ./ml
COPY docker/backend-entrypoint.sh /usr/local/bin/backend-entrypoint.sh

# Normalize CRLF -> LF in case built from a Windows checkout
RUN sed -i 's/\r$//' /usr/local/bin/backend-entrypoint.sh && \
    chmod +x /usr/local/bin/backend-entrypoint.sh

EXPOSE 8000

HEALTHCHECK --interval=20s --timeout=5s --start-period=120s --retries=5 \
  CMD curl -fsS http://localhost:8000/api/health || exit 1

ENTRYPOINT ["/usr/local/bin/backend-entrypoint.sh"]
