"""Complete RAG pipeline using ChromaDB and Sentence Transformers.

Includes:
  1. Markdown ingestion with YAML frontmatter metadata extraction
  2. Section-aware overlapping chunking
  3. Dense embeddings via Sentence Transformers (explicit TF-IDF fallback ONLY if
     offline model download fails, clearly reported in metadata)
  4. Persistent ChromaDB vector store with metadata filtering
  5. Cosine similarity threshold to prevent unsupported hallucinations
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.core.config import get_settings

logger = logging.getLogger("finguard.rag")


def _parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    match = re.match(r"^---\s*\n(.*?)\n---\s*\n(.*)$", text, flags=re.DOTALL)
    if not match:
        return {}, text
    meta_block, body = match.group(1), match.group(2)
    meta: dict[str, str] = {}
    for line in meta_block.splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip()
    return meta, body


def _chunk_markdown(body: str, chunk_size: int = 750, overlap: int = 120) -> list[dict[str, str]]:
    """Split markdown by headings first, then slide with overlap if sections are long."""
    sections = re.split(r"\n(?=#{1,3}\s+)", body.strip())
    chunks: list[dict[str, str]] = []
    for sec in sections:
        sec_clean = sec.strip()
        if not sec_clean or len(sec_clean) < 40:
            continue
        heading_match = re.match(r"^(#{1,3})\s+(.+)", sec_clean)
        heading = heading_match.group(2).strip() if heading_match else "General"
        if len(sec_clean) <= chunk_size:
            chunks.append({"heading": heading, "text": sec_clean})
        else:
            start = 0
            while start < len(sec_clean):
                end = min(len(sec_clean), start + chunk_size)
                piece = sec_clean[start:end].strip()
                if len(piece) >= 50:
                    chunks.append({"heading": heading, "text": piece})
                if end >= len(sec_clean):
                    break
                start = max(start + 1, end - overlap)
    return chunks


class PolicyRAGPipeline:
    """ChromaDB + SentenceTransformers semantic retrieval engine."""

    COLLECTION_NAME = "finguard_investigation_policies"

    def __init__(self, kb_dir: Path | None = None, persist_dir: Path | None = None) -> None:
        settings = get_settings()
        self.kb_dir = kb_dir or settings.resolve_path(settings.knowledge_base_dir)
        self.persist_dir = persist_dir or settings.resolve_path(settings.chroma_persist_dir)
        self.embedding_model_name = settings.embedding_model
        self.min_similarity = settings.rag_min_similarity

        self.backend_mode = "uninitialized"
        self.chroma_client: Any = None
        self.collection: Any = None
        self.embedder: Any = None

        # Fallback TF-IDF index (ONLY used if sentence-transformers/chromadb fails)
        self._fallback_docs: list[dict[str, Any]] = []
        self._tfidf: TfidfVectorizer | None = None
        self._tfidf_matrix: Any = None

    def _load_documents(self) -> list[dict[str, Any]]:
        if not self.kb_dir.exists():
            logger.warning("Knowledge base directory not found: %s", self.kb_dir)
            return []
        records: list[dict[str, Any]] = []
        for path in sorted(self.kb_dir.glob("*.md")):
            raw = path.read_text(encoding="utf-8")
            meta, body = _parse_frontmatter(raw)
            doc_id = meta.get("doc_id", path.stem.upper())
            title = meta.get("title", path.stem.replace("_", " ").title())
            chunks = _chunk_markdown(body)
            for idx, ch in enumerate(chunks):
                records.append(
                    {
                        "id": f"{doc_id}::chunk-{idx}",
                        "text": f"{title} — {ch['heading']}\n\n{ch['text']}",
                        "metadata": {
                            "doc_id": doc_id,
                            "title": title,
                            "heading": ch["heading"],
                            "doc_type": meta.get("doc_type", "guideline"),
                            "category": meta.get("category", "general"),
                            "risk_level": meta.get("risk_level", "all"),
                            "source": meta.get("source", path.name),
                            "filename": path.name,
                            "version": meta.get("version", "1.0.0"),
                            "is_educational_example": "true",
                        },
                    }
                )
        return records

    def ingest(self, force_rebuild: bool = True) -> dict[str, Any]:
        """Ingest knowledge base documents into ChromaDB with dense embeddings."""
        records = self._load_documents()
        if not records:
            return {"status": "empty", "chunk_count": 0, "backend_mode": "empty"}

        # Always prepare clean TF-IDF fallback metadata only if needed
        try:
            import chromadb
            from sentence_transformers import SentenceTransformer

            self.persist_dir.mkdir(parents=True, exist_ok=True)
            self.chroma_client = chromadb.PersistentClient(path=str(self.persist_dir))
            if force_rebuild:
                try:
                    self.chroma_client.delete_collection(self.COLLECTION_NAME)
                except Exception:
                    pass
            self.collection = self.chroma_client.get_or_create_collection(
                name=self.COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"},
            )
            if self.collection.count() == 0 or force_rebuild:
                self.embedder = SentenceTransformer(self.embedding_model_name)
                texts = [r["text"] for r in records]
                embeddings = self.embedder.encode(texts, normalize_embeddings=True).tolist()
                self.collection.add(
                    ids=[r["id"] for r in records],
                    documents=texts,
                    embeddings=embeddings,
                    metadatas=[r["metadata"] for r in records],
                )
            self.backend_mode = f"chromadb+{self.embedding_model_name}"
            logger.info("RAG indexed %d chunks into ChromaDB (%s).", self.collection.count(), self.embedding_model_name)
            return {
                "status": "indexed",
                "chunk_count": int(self.collection.count()),
                "document_count": len({r["metadata"]["doc_id"] for r in records}),
                "backend_mode": self.backend_mode,
            }
        except Exception as exc:
            logger.warning(
                "ChromaDB/SentenceTransformer unavailable (%s); activating explicit TF-IDF lexical fallback.",
                exc,
            )
            self._build_tfidf_fallback(records)
            return {
                "status": "indexed_fallback",
                "chunk_count": len(records),
                "document_count": len({r["metadata"]["doc_id"] for r in records}),
                "backend_mode": self.backend_mode,
            }

    def _build_tfidf_fallback(self, records: list[dict[str, Any]]) -> None:
        self._fallback_docs = records
        self._tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=4000)
        self._tfidf_matrix = self._tfidf.fit_transform([r["text"] for r in records])
        self.backend_mode = "tfidf_lexical_fallback"

    def ensure_ready(self) -> None:
        if self.backend_mode != "uninitialized":
            return
        # Try loading existing ChromaDB collection first without re-encoding
        try:
            import chromadb

            if self.persist_dir.exists():
                client = chromadb.PersistentClient(path=str(self.persist_dir))
                existing = client.get_collection(self.COLLECTION_NAME)
                if existing.count() > 0:
                    self.chroma_client = client
                    self.collection = existing
                    self.backend_mode = f"chromadb+{self.embedding_model_name}"
                    return
        except Exception:
            pass
        # Otherwise index cleanly (use fast fallback if sentence-transformers download disabled)
        self.ingest(force_rebuild=False)

    def retrieve(
        self,
        query: str,
        top_k: int = 4,
        category: str | None = None,
        risk_level: str | None = None,
        min_similarity: float | None = None,
    ) -> dict[str, Any]:
        """Retrieve relevant policy passages with citations and similarity cutoff."""
        self.ensure_ready()
        cutoff = self.min_similarity if min_similarity is None else min_similarity
        q = (query or "").strip()
        if not q:
            return {"query": q, "backend_mode": self.backend_mode, "has_relevant_context": False, "results": []}

        results: list[dict[str, Any]] = []

        if self.backend_mode.startswith("chromadb") and self.collection is not None:
            try:
                if self.embedder is None:
                    from sentence_transformers import SentenceTransformer

                    try:
                        self.embedder = SentenceTransformer(self.embedding_model_name, local_files_only=True)
                    except Exception:
                        self.embedder = SentenceTransformer(self.embedding_model_name)
                q_emb = self.embedder.encode([q], normalize_embeddings=True).tolist()

                where_filter: dict[str, Any] | None = None
                clauses = []
                if category:
                    clauses.append({"category": category})
                if risk_level and risk_level.lower() != "all":
                    clauses.append({"risk_level": risk_level.lower()})
                if len(clauses) == 1:
                    where_filter = clauses[0]
                elif len(clauses) > 1:
                    where_filter = {"$and": clauses}

                resp = self.collection.query(
                    query_embeddings=q_emb,
                    n_results=top_k,
                    where=where_filter,
                    include=["documents", "metadatas", "distances"],
                )
                docs = (resp.get("documents") or [[]])[0]
                metas = (resp.get("metadatas") or [[]])[0]
                dists = (resp.get("distances") or [[]])[0]
                ids = (resp.get("ids") or [[]])[0]

                for cid, doc_text, meta, dist in zip(ids, docs, metas, dists):
                    score = max(0.0, min(1.0, 1.0 - float(dist)))
                    if score >= cutoff:
                        results.append(
                            {
                                "chunk_id": cid,
                                "doc_id": meta.get("doc_id"),
                                "document_name": meta.get("title"),
                                "heading": meta.get("heading"),
                                "category": meta.get("category"),
                                "doc_type": meta.get("doc_type"),
                                "source": meta.get("source"),
                                "filename": meta.get("filename"),
                                "score": round(score, 4),
                                "passage": doc_text[:650],
                                "is_educational_example": True,
                            }
                        )
            except Exception as exc:
                logger.warning("ChromaDB query failed (%s); falling back to lexical TF-IDF search.", exc)
                if not self._fallback_docs:
                    self._build_tfidf_fallback(self._load_documents())

        if not results and self._tfidf is not None and self._tfidf_matrix is not None:
            q_vec = self._tfidf.transform([q])
            sims = cosine_similarity(q_vec, self._tfidf_matrix).ravel()
            order = np.argsort(sims)[::-1]
            lexical_cutoff = min(cutoff, 0.08)
            for idx in order:
                if len(results) >= top_k:
                    break
                rec = self._fallback_docs[int(idx)]
                meta = rec["metadata"]
                if category and meta.get("category") != category:
                    continue
                if risk_level and risk_level.lower() != "all" and meta.get("risk_level") not in (risk_level.lower(), "all"):
                    continue
                score = float(sims[int(idx)])
                if score >= lexical_cutoff:
                    results.append(
                        {
                            "chunk_id": rec["id"],
                            "doc_id": meta.get("doc_id"),
                            "document_name": meta.get("title"),
                            "heading": meta.get("heading"),
                            "category": meta.get("category"),
                            "doc_type": meta.get("doc_type"),
                            "source": meta.get("source"),
                            "filename": meta.get("filename"),
                            "score": round(score, 4),
                            "passage": rec["text"][:650],
                            "is_educational_example": True,
                        }
                    )

        return {
            "query": q,
            "backend_mode": self.backend_mode,
            "has_relevant_context": len(results) > 0,
            "results": results,
            "note": (
                "Retrieved passages are synthetic educational examples from the FinGuard AI "
                "knowledge base — not official financial regulations or PayPal policies."
                if results
                else "No matching policy passages met the similarity threshold in the knowledge base."
            ),
        }


_rag_singleton: PolicyRAGPipeline | None = None


def get_rag_pipeline() -> PolicyRAGPipeline:
    global _rag_singleton
    if _rag_singleton is None:
        _rag_singleton = PolicyRAGPipeline()
    return _rag_singleton
