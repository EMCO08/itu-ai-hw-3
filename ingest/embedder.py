"""
Embedder — generates embeddings and stores chunks in ChromaDB.

Primary:   Ollama nomic-embed-text (local REST API)
Fallback:  sentence-transformers all-MiniLM-L6-v2

Uses a single ChromaDB collection ("wiki_rag") with metadata filtering
(Option B from the PRD).
"""

import logging
import os
import sys
from datetime import datetime

import chromadb
import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

logger = logging.getLogger(__name__)

OLLAMA_EMBED_URL = "http://localhost:11434/api/embeddings"  # Ollama v0.1+
OLLAMA_EMBED_MODEL = "nomic-embed-text"

CHROMA_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data", "chroma_db",
)
COLLECTION_NAME = "wiki_rag"
COLLECTION_METADATA = {"hnsw:space": "cosine"}  # cosine works best for nomic-embed-text


# ──────────────────────────────────────────────────────────
#  ChromaDB-compatible Embedding Functions
# ──────────────────────────────────────────────────────────

class OllamaEmbeddingFunction:
    """Call Ollama REST API for embeddings (nomic-embed-text).

    nomic-embed-text requires task-specific prefixes:
      - 'search_document: ' for documents (used during ingestion)
      - 'search_query: '    for queries  (used during retrieval)
    Without these prefixes, documents and queries end up in different
    embedding sub-spaces and similarity search returns garbage results.
    """

    def __init__(self, model: str = OLLAMA_EMBED_MODEL, url: str = OLLAMA_EMBED_URL):
        self.model = model
        self.url = url

    def _embed(self, texts: list[str], prefix: str = "") -> list[list[float]]:
        """Embed a list of texts with an optional prefix."""
        embeddings = []
        for text in texts:
            resp = requests.post(
                self.url,
                json={"model": self.model, "prompt": f"{prefix}{text}"},
                timeout=120,
            )
            resp.raise_for_status()
            embeddings.append(resp.json()["embedding"])
        return embeddings

    def __call__(self, input: list[str]) -> list[list[float]]:
        """Embed documents (called during ingestion/upsert)."""
        return self._embed(input, prefix="search_document: ")

    def embed_query(self, input: list[str]) -> list[list[float]]:
        """Embed queries (called during retrieval by ChromaDB 1.5+)."""
        return self._embed(input, prefix="search_query: ")

    @staticmethod
    def name() -> str:
        return "ollama_nomic_embed_text"

    @staticmethod
    def build_from_config(config: dict):
        return OllamaEmbeddingFunction()



class SentenceTransformerEmbeddingFunction:
    """Fallback embedding using sentence-transformers (all-MiniLM-L6-v2)."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name)

    def __call__(self, input: list[str]) -> list[list[float]]:
        return self.model.encode(input, show_progress_bar=False).tolist()

    def embed_query(self, input: list[str]) -> list[list[float]]:
        """ChromaDB 1.5+ calls this for query-time embedding."""
        return self.__call__(input)

    @staticmethod
    def name() -> str:
        return "sentence_transformer_minilm"

    @staticmethod
    def build_from_config(config: dict):
        return SentenceTransformerEmbeddingFunction()


def _get_embedding_function():
    """Try Ollama first; fall back to sentence-transformers."""
    try:
        resp = requests.get("http://localhost:11434/api/tags", timeout=5)
        resp.raise_for_status()
        logger.info("Ollama detected — using nomic-embed-text for embeddings.")
        return OllamaEmbeddingFunction()
    except Exception:
        logger.warning(
            "Ollama not reachable — falling back to sentence-transformers."
        )
        return SentenceTransformerEmbeddingFunction()


# ──────────────────────────────────────────────────────────
#  Embedder class
# ──────────────────────────────────────────────────────────

class Embedder:
    """Generates embeddings and upserts chunks into ChromaDB."""

    def __init__(self, chroma_path: str = CHROMA_PATH):
        self.ef = _get_embedding_function()
        self.client = chromadb.PersistentClient(path=chroma_path)
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=self.ef,
            metadata=COLLECTION_METADATA,
        )

    def embed_and_store(self, chunks: list[dict]) -> list[str]:
        """
        Embed a list of chunk dicts and store them in ChromaDB.

        Each chunk dict must contain:
            text, entity_name, entity_type, chunk_index, source_url

        Returns a list of generated ChromaDB document IDs.
        """
        if not chunks:
            return []

        ids: list[str] = []
        documents: list[str] = []
        metadatas: list[dict] = []

        now = datetime.utcnow().isoformat()

        for c in chunks:
            # Deterministic ID: entity_name + chunk_index → idempotent upsert
            doc_id = f"{c['entity_name']}__chunk_{c['chunk_index']}"
            ids.append(doc_id)
            documents.append(c["text"])
            metadatas.append({
                "entity_name": c["entity_name"],
                "entity_type": c["entity_type"],
                "chunk_index": c["chunk_index"],
                "source_url": c["source_url"],
                "ingested_at": now,
            })

        # Upsert (idempotent — safe to re-run)
        self.collection.upsert(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
        )

        logger.info(
            "Stored %d chunks for '%s' in ChromaDB.",
            len(ids),
            chunks[0]["entity_name"],
        )
        return ids

    def get_collection_count(self) -> int:
        """Return total number of documents in the collection."""
        return self.collection.count()

    def reset_collection(self) -> None:
        """Delete and re-create the collection (destructive!)."""
        self.client.delete_collection(COLLECTION_NAME)
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=self.ef,
            metadata=COLLECTION_METADATA,
        )
