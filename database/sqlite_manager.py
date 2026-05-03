"""
SQLite Manager — stores raw Wikipedia text and chunk metadata.

Tables:
  - entities: raw page text, entity type (person/place), URL, summary
  - chunks:  individual text chunks linked to entities, with ChromaDB IDs
"""

import sqlite3
import os
from datetime import datetime
from typing import Optional


# Default DB path inside the data/ directory
DEFAULT_DB_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data", "wiki_rag.db"
)


class SQLiteManager:
    """Thread-safe SQLite wrapper for the wiki-rag project."""

    def __init__(self, db_path: str = DEFAULT_DB_PATH):
        self.db_path = db_path
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self._init_db()

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------

    def _get_conn(self) -> sqlite3.Connection:
        """Create a new connection (safe for multi-threaded Streamlit)."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        """Create tables if they don't exist."""
        conn = self._get_conn()
        try:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS entities (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL UNIQUE,
                    type TEXT NOT NULL,                  -- 'person' | 'place'
                    wikipedia_url TEXT,
                    raw_text TEXT,
                    summary TEXT,
                    ingested_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    entity_id INTEGER REFERENCES entities(id),
                    chunk_index INTEGER,
                    chunk_text TEXT,
                    chroma_id TEXT                       -- maps to ChromaDB document id
                );
            """)
            conn.commit()
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Entity CRUD
    # ------------------------------------------------------------------

    def entity_exists(self, name: str) -> bool:
        """Check if an entity has already been ingested."""
        conn = self._get_conn()
        try:
            row = conn.execute(
                "SELECT 1 FROM entities WHERE name = ?", (name,)
            ).fetchone()
            return row is not None
        finally:
            conn.close()

    def insert_entity(
        self,
        name: str,
        entity_type: str,
        wikipedia_url: str,
        raw_text: str,
        summary: str,
    ) -> int:
        """Insert a new entity and return its id."""
        conn = self._get_conn()
        try:
            cur = conn.execute(
                """INSERT INTO entities (name, type, wikipedia_url, raw_text, summary, ingested_at)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (name, entity_type, wikipedia_url, raw_text, summary,
                 datetime.utcnow().isoformat()),
            )
            conn.commit()
            return cur.lastrowid
        finally:
            conn.close()

    def get_entity_id(self, name: str) -> Optional[int]:
        """Return entity id or None."""
        conn = self._get_conn()
        try:
            row = conn.execute(
                "SELECT id FROM entities WHERE name = ?", (name,)
            ).fetchone()
            return row["id"] if row else None
        finally:
            conn.close()

    def get_all_entities(self) -> list[dict]:
        """Return all entities as list of dicts."""
        conn = self._get_conn()
        try:
            rows = conn.execute(
                "SELECT id, name, type, wikipedia_url, summary, ingested_at FROM entities ORDER BY name"
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def get_entity_count(self) -> int:
        """Return the total number of ingested entities."""
        conn = self._get_conn()
        try:
            row = conn.execute("SELECT COUNT(*) as cnt FROM entities").fetchone()
            return row["cnt"]
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Chunk CRUD
    # ------------------------------------------------------------------

    def insert_chunks(
        self, entity_id: int, chunks: list[dict]
    ) -> None:
        """
        Bulk-insert chunks for an entity.

        Each dict in *chunks* must have keys:
            chunk_index, chunk_text, chroma_id
        """
        conn = self._get_conn()
        try:
            conn.executemany(
                """INSERT INTO chunks (entity_id, chunk_index, chunk_text, chroma_id)
                   VALUES (?, ?, ?, ?)""",
                [
                    (entity_id, c["chunk_index"], c["chunk_text"], c["chroma_id"])
                    for c in chunks
                ],
            )
            conn.commit()
        finally:
            conn.close()

    def get_chunks_by_entity(self, entity_id: int) -> list[dict]:
        """Return all chunks for a given entity."""
        conn = self._get_conn()
        try:
            rows = conn.execute(
                "SELECT * FROM chunks WHERE entity_id = ? ORDER BY chunk_index",
                (entity_id,),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def get_chunk_count(self) -> int:
        """Return the total number of stored chunks."""
        conn = self._get_conn()
        try:
            row = conn.execute("SELECT COUNT(*) as cnt FROM chunks").fetchone()
            return row["cnt"]
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """Drop and re-create all tables (destructive!)."""
        conn = self._get_conn()
        try:
            conn.executescript("""
                DROP TABLE IF EXISTS chunks;
                DROP TABLE IF EXISTS entities;
            """)
            conn.commit()
        finally:
            conn.close()
        self._init_db()
