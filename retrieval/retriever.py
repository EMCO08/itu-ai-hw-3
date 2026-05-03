"""
Retriever — queries ChromaDB for relevant chunks using metadata filtering.

Uses the QueryClassifier to determine:
  1. Entity type (person / place / both)
  2. Specific entity names mentioned in the query

When specific entities are detected, filters by entity_name for precise
results. Otherwise falls back to type-only filtering + vector similarity.
"""

import logging
import os
import sys

import chromadb

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from retrieval.query_classifier import classify_query, detect_entities
from ingest.embedder import _get_embedding_function, CHROMA_PATH, COLLECTION_NAME, COLLECTION_METADATA

logger = logging.getLogger(__name__)


class Retriever:
    """Queries ChromaDB for relevant Wikipedia chunks."""

    def __init__(self, chroma_path: str = CHROMA_PATH):
        self.ef = _get_embedding_function()
        self.client = chromadb.PersistentClient(path=chroma_path)
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=self.ef,
            metadata=COLLECTION_METADATA,
        )

    def retrieve(
        self,
        query: str,
        n_results: int = 5,
        entity_type_override: str | None = None,
    ) -> list[dict]:
        """
        Retrieve the most relevant chunks for a query.

        Strategy:
          1. Detect specific entity names in the query
          2. If found → filter by entity_name(s) for precise results
          3. If not found → filter by entity_type only (vector similarity)

        Args:
            query:                the user question.
            n_results:            how many chunks to return (1-10).
            entity_type_override: force 'person', 'place', or 'both'.

        Returns:
            A list of dicts, each with keys: text, metadata, distance.
        """
        # Step 1: Detect specific entities and classify type
        matched_entities = detect_entities(query)
        entity_type = entity_type_override or classify_query(query)
        logger.info(
            "Query classified as: %s | Matched entities: %s",
            entity_type, matched_entities
        )

        # Step 2: Build the where-filter
        where_filter = self._build_where_filter(entity_type, matched_entities)

        # Step 3: Query ChromaDB
        results = self.collection.query(
            query_texts=[query],
            n_results=min(n_results, 10),
            where=where_filter,
            include=["documents", "metadatas", "distances"],
        )

        # Flatten the nested lists returned by Chroma
        if not results["documents"] or not results["documents"][0]:
            return []

        return [
            {
                "text": doc,
                "metadata": meta,
                "distance": dist,
            }
            for doc, meta, dist in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            )
        ]

    @staticmethod
    def _build_where_filter(
        entity_type: str,
        matched_entities: list[str],
    ) -> dict | None:
        """Build the ChromaDB where-filter based on classification results."""

        # Case 1: Specific entities detected → filter by name(s)
        if matched_entities:
            if len(matched_entities) == 1:
                return {"entity_name": {"$eq": matched_entities[0]}}
            else:
                # Multiple entities (e.g. "Compare Messi and Ronaldo")
                return {"entity_name": {"$in": matched_entities}}

        # Case 2: No specific entity → filter by type only
        if entity_type != "both":
            return {"entity_type": {"$eq": entity_type}}

        # Case 3: Ambiguous → no filter (search everything)
        return None

    def get_collection_count(self) -> int:
        """Return total documents in the collection."""
        return self.collection.count()
