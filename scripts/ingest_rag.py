"""CLI script to ingest educational investigation policies into ChromaDB."""

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "backend"))

from app.core.logging_config import configure_logging  # noqa: E402
from app.rag.pipeline import PolicyRAGPipeline  # noqa: E402


def main():
    configure_logging()
    rag = PolicyRAGPipeline()
    result = rag.ingest(force_rebuild=True)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
