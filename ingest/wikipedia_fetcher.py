"""
Wikipedia Fetcher — downloads article text from Wikipedia using wikipedia-api.

Stores the raw text, summary, and URL into SQLite via the SQLiteManager.
Skips entities that have already been ingested (idempotent).
"""

import logging
import sys
import os

import wikipediaapi

# Ensure the project root is on sys.path so sibling packages can be imported
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from database.sqlite_manager import SQLiteManager

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────
#  Entity lists (mandatory 20 people + 20 places from PRD)
# ──────────────────────────────────────────────────────────

PEOPLE: list[str] = [
    "Albert Einstein",
    "Marie Curie",
    "Leonardo da Vinci",
    "William Shakespeare",
    "Ada Lovelace",
    "Nikola Tesla",
    "Lionel Messi",
    "Cristiano Ronaldo",
    "Taylor Swift",
    "Frida Kahlo",
    "Isaac Newton",
    "Charles Darwin",
    "Cleopatra",
    "Napoleon Bonaparte",
    "Mahatma Gandhi",
    "Nelson Mandela",
    "Steve Jobs",
    "Elon Musk",
    "Aristotle",
    "Wolfgang Amadeus Mozart",
]

PLACES: list[str] = [
    "Eiffel Tower",
    "Great Wall of China",
    "Taj Mahal",
    "Grand Canyon",
    "Machu Picchu",
    "Colosseum",
    "Hagia Sophia",
    "Statue of Liberty",
    "Pyramids of Giza",
    "Mount Everest",
    "Stonehenge",
    "Angkor Wat",
    "Chichen Itza",
    "Petra",
    "Acropolis of Athens",
    "Sydney Opera House",
    "Big Ben",
    "Vatican City",
    "Niagara Falls",
    "Amazon rainforest",
]


class WikipediaFetcher:
    """Fetches Wikipedia articles and persists them in SQLite."""

    def __init__(self, db: SQLiteManager | None = None):
        self.wiki = wikipediaapi.Wikipedia(
            language="en",
            extract_format=wikipediaapi.ExtractFormat.WIKI,
            user_agent="BLG483E-RAG/1.0 (university homework project)",
        )
        self.db = db or SQLiteManager()

    def fetch_page(self, title: str) -> dict:
        """
        Fetch a single Wikipedia page.

        Returns dict with keys: title, text, url, summary.
        Raises ValueError if the page does not exist.
        """
        page = self.wiki.page(title)
        if not page.exists():
            raise ValueError(f"Wikipedia page not found: {title}")
        return {
            "title": page.title,
            "text": page.text,
            "url": page.fullurl,
            "summary": page.summary,
        }

    def fetch_and_store(self, name: str, entity_type: str) -> int | None:
        """
        Fetch a Wikipedia article and store it in SQLite.

        Returns the entity id, or None if the entity was already ingested.
        """
        if self.db.entity_exists(name):
            logger.info("Already ingested, skipping: %s", name)
            return None

        data = self.fetch_page(name)
        entity_id = self.db.insert_entity(
            name=data["title"],
            entity_type=entity_type,
            wikipedia_url=data["url"],
            raw_text=data["text"],
            summary=data["summary"],
        )
        logger.info("Ingested: %s (id=%d, chars=%d)", name, entity_id, len(data["text"]))
        return entity_id

    def fetch_all(self, progress_callback=None) -> dict:
        """
        Fetch all mandatory entities (people + places).

        Args:
            progress_callback: optional callable(name, entity_type, status)

        Returns summary dict with counts.
        """
        stats = {"success": 0, "skipped": 0, "failed": [], "total": len(PEOPLE) + len(PLACES)}

        all_entities = [(name, "person") for name in PEOPLE] + [
            (name, "place") for name in PLACES
        ]

        for name, etype in all_entities:
            try:
                result = self.fetch_and_store(name, etype)
                if result is None:
                    stats["skipped"] += 1
                else:
                    stats["success"] += 1
                if progress_callback:
                    progress_callback(name, etype, "ok")
            except Exception as exc:
                logger.error("Failed to fetch %s: %s", name, exc)
                stats["failed"].append((name, str(exc)))
                if progress_callback:
                    progress_callback(name, etype, f"error: {exc}")

        return stats
