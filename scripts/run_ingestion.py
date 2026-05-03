"""
Ingestion Pipeline — fetches Wikipedia articles, chunks them, embeds them,
and stores everything in SQLite + ChromaDB.

Usage:
    python scripts/run_ingestion.py                         # ingest all entities
    python scripts/run_ingestion.py --entity "Albert Einstein" --type person  # single entity

Features:
    - Idempotent: skips already-ingested entities (checks SQLite)
    - Progress bar via tqdm
    - Error resilience: logs failures, continues with remaining entities
"""

import argparse
import logging
import os
import sys

# Ensure the project root is importable
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from tqdm import tqdm

from database.sqlite_manager import SQLiteManager
from ingest.wikipedia_fetcher import WikipediaFetcher, PEOPLE, PLACES
from ingest.chunker import chunk_entity
from ingest.embedder import Embedder

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("ingestion")


def ingest_entity(
    name: str,
    entity_type: str,
    fetcher: WikipediaFetcher,
    embedder: Embedder,
    db: SQLiteManager,
) -> str:
    """
    Ingest a single entity end-to-end.

    Returns a status string: 'ingested', 'skipped', or 'error: <msg>'.
    """
    # 1. Check if already ingested (by input name)
    if db.entity_exists(name):
        return "skipped"

    # 2. Fetch from Wikipedia
    try:
        data = fetcher.fetch_page(name)
    except Exception as exc:
        return f"error: fetch failed — {exc}"

    # 2b. Check again with canonical Wikipedia title (handles redirects
    #     e.g. "Napoleon Bonaparte" → "Napoleon", "Pyramids of Giza" → "Giza pyramid complex")
    if data["title"] != name and db.entity_exists(data["title"]):
        return "skipped"

    # 3. Store raw text in SQLite
    try:
        entity_id = db.insert_entity(
            name=data["title"],
            entity_type=entity_type,
            wikipedia_url=data["url"],
            raw_text=data["text"],
            summary=data["summary"],
        )
    except Exception as exc:
        return f"error: SQLite insert failed — {exc}"

    # 4. Chunk the text
    chunks = chunk_entity(
        raw_text=data["text"],
        entity_name=data["title"],
        entity_type=entity_type,
        source_url=data["url"],
    )

    if not chunks:
        return "error: no chunks produced"

    # 5. Embed and store in ChromaDB
    try:
        chroma_ids = embedder.embed_and_store(chunks)
    except Exception as exc:
        return f"error: embedding failed — {exc}"

    # 6. Store chunk metadata in SQLite
    try:
        db.insert_chunks(
            entity_id=entity_id,
            chunks=[
                {
                    "chunk_index": c["chunk_index"],
                    "chunk_text": c["text"],
                    "chroma_id": cid,
                }
                for c, cid in zip(chunks, chroma_ids)
            ],
        )
    except Exception as exc:
        return f"error: chunk insert failed — {exc}"

    return "ingested"


def run_full_ingestion() -> None:
    """Ingest all mandatory entities (20 people + 20 places)."""
    db = SQLiteManager()
    fetcher = WikipediaFetcher(db=db)
    embedder = Embedder()

    all_entities = [(name, "person") for name in PEOPLE] + [
        (name, "place") for name in PLACES
    ]

    stats = {"ingested": 0, "skipped": 0, "errors": []}

    print(f"\n{'='*60}")
    print(f"  Wikipedia RAG — Ingestion Pipeline")
    print(f"  Entities to process: {len(all_entities)}")
    print(f"{'='*60}\n")

    for name, etype in tqdm(all_entities, desc="Ingesting", unit="entity"):
        status = ingest_entity(name, etype, fetcher, embedder, db)

        if status == "ingested":
            stats["ingested"] += 1
        elif status == "skipped":
            stats["skipped"] += 1
        else:
            stats["errors"].append((name, status))
            logger.error("%s: %s", name, status)

    # Summary
    print(f"\n{'='*60}")
    print(f"  Ingestion Complete!")
    print(f"  ✅ Ingested: {stats['ingested']}")
    print(f"  ⏭️  Skipped:  {stats['skipped']}")
    print(f"  ❌ Errors:   {len(stats['errors'])}")
    if stats["errors"]:
        for name, err in stats["errors"]:
            print(f"     • {name}: {err}")
    print(f"\n  SQLite entities: {db.get_entity_count()}")
    print(f"  ChromaDB docs:   {embedder.get_collection_count()}")
    print(f"{'='*60}\n")


def run_single_ingestion(entity_name: str, entity_type: str) -> None:
    """Ingest a single entity by name and type."""
    db = SQLiteManager()
    fetcher = WikipediaFetcher(db=db)
    embedder = Embedder()

    print(f"\nIngesting: {entity_name} (type={entity_type})")
    status = ingest_entity(entity_name, entity_type, fetcher, embedder, db)
    print(f"Result: {status}\n")


def main():
    parser = argparse.ArgumentParser(description="Wikipedia RAG Ingestion Pipeline")
    parser.add_argument(
        "--entity",
        type=str,
        default=None,
        help="Name of a single entity to ingest (e.g. 'Albert Einstein')",
    )
    parser.add_argument(
        "--type",
        type=str,
        choices=["person", "place"],
        default=None,
        help="Entity type: 'person' or 'place' (required with --entity)",
    )
    args = parser.parse_args()

    if args.entity:
        if not args.type:
            parser.error("--type is required when using --entity")
        run_single_ingestion(args.entity, args.type)
    else:
        run_full_ingestion()


if __name__ == "__main__":
    main()
