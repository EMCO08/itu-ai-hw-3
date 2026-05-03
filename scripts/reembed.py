"""
Re-embed script — re-creates ChromaDB collection from existing SQLite data.

This is MUCH faster than full ingestion because it skips Wikipedia API calls.
Use this after changing the embedding model or distance metric.

Usage:
    python scripts/reembed.py
"""

import logging
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from tqdm import tqdm
from database.sqlite_manager import SQLiteManager
from ingest.chunker import chunk_entity
from ingest.embedder import Embedder

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("reembed")


def main():
    db = SQLiteManager()
    entities = db.get_all_entities()

    if not entities:
        print("No entities in SQLite. Run ingestion first.")
        return

    # Delete old ChromaDB collection and create fresh one (with cosine)
    embedder = Embedder()
    embedder.reset_collection()
    print(f"Reset ChromaDB collection. Re-embedding {len(entities)} entities...\n")

    for entity in tqdm(entities, desc="Re-embedding", unit="entity"):
        # Get raw text from SQLite
        conn = db._get_conn()
        try:
            row = conn.execute(
                "SELECT raw_text, wikipedia_url FROM entities WHERE id = ?",
                (entity["id"],),
            ).fetchone()
        finally:
            conn.close()

        if not row or not row["raw_text"]:
            logger.warning("No text for %s, skipping.", entity["name"])
            continue

        # Chunk the text
        chunks = chunk_entity(
            raw_text=row["raw_text"],
            entity_name=entity["name"],
            entity_type=entity["type"],
            source_url=row["wikipedia_url"] or "",
        )

        if not chunks:
            continue

        # Embed and store
        embedder.embed_and_store(chunks)

    print(f"\nDone! ChromaDB now has {embedder.get_collection_count()} documents.")


if __name__ == "__main__":
    main()
