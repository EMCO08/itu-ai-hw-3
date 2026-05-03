"""
Query Classifier — rule-based keyword matching to determine query type
and detect specific entity names mentioned in the query.

Returns:
  - entity_type: 'person', 'place', or 'both'
  - matched_entities: list of entity names found in the query (may be empty)

When specific entities are detected, the retriever can filter ChromaDB
by entity_name for precise results. When no specific entity is detected,
it falls back to type-only filtering + vector similarity.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ──────────────────────────────────────────────────────────
#  Known entities (used for entity-name detection in queries)
# ──────────────────────────────────────────────────────────

KNOWN_PEOPLE: dict[str, str] = {
    # keyword fragment → canonical entity name
    "albert einstein": "Albert Einstein",
    "einstein": "Albert Einstein",
    "marie curie": "Marie Curie",
    "curie": "Marie Curie",
    "leonardo da vinci": "Leonardo da Vinci",
    "da vinci": "Leonardo da Vinci",
    "leonardo": "Leonardo da Vinci",
    "william shakespeare": "William Shakespeare",
    "shakespeare": "William Shakespeare",
    "ada lovelace": "Ada Lovelace",
    "lovelace": "Ada Lovelace",
    "nikola tesla": "Nikola Tesla",
    "tesla": "Nikola Tesla",
    "lionel messi": "Lionel Messi",
    "messi": "Lionel Messi",
    "cristiano ronaldo": "Cristiano Ronaldo",
    "ronaldo": "Cristiano Ronaldo",
    "taylor swift": "Taylor Swift",
    "swift": "Taylor Swift",
    "frida kahlo": "Frida Kahlo",
    "kahlo": "Frida Kahlo",
    "isaac newton": "Isaac Newton",
    "newton": "Isaac Newton",
    "charles darwin": "Charles Darwin",
    "darwin": "Charles Darwin",
    "cleopatra": "Cleopatra",
    "napoleon": "Napoleon",
    "napoleon bonaparte": "Napoleon",
    "mahatma gandhi": "Mahatma Gandhi",
    "gandhi": "Mahatma Gandhi",
    "nelson mandela": "Nelson Mandela",
    "mandela": "Nelson Mandela",
    "steve jobs": "Steve Jobs",
    "jobs": "Steve Jobs",
    "elon musk": "Elon Musk",
    "musk": "Elon Musk",
    "aristotle": "Aristotle",
    "mozart": "Wolfgang Amadeus Mozart",
    "wolfgang amadeus mozart": "Wolfgang Amadeus Mozart",
}

KNOWN_PLACES: dict[str, str] = {
    "eiffel tower": "Eiffel Tower",
    "eiffel": "Eiffel Tower",
    "great wall of china": "Great Wall of China",
    "great wall": "Great Wall of China",
    "taj mahal": "Taj Mahal",
    "grand canyon": "Grand Canyon",
    "machu picchu": "Machu Picchu",
    "colosseum": "Colosseum",
    "hagia sophia": "Hagia Sophia",
    "statue of liberty": "Statue of Liberty",
    "pyramids of giza": "Giza pyramid complex",
    "pyramids": "Giza pyramid complex",
    "giza": "Giza pyramid complex",
    "mount everest": "Mount Everest",
    "everest": "Mount Everest",
    "stonehenge": "Stonehenge",
    "angkor wat": "Angkor Wat",
    "chichen itza": "Chichen Itza",
    "petra": "Petra",
    "acropolis": "Acropolis of Athens",
    "sydney opera house": "Sydney Opera House",
    "sydney opera": "Sydney Opera House",
    "big ben": "Big Ben",
    "vatican city": "Vatican City",
    "vatican": "Vatican City",
    "niagara falls": "Niagara Falls",
    "niagara": "Niagara Falls",
    "amazon rainforest": "Amazon rainforest",
    "amazon": "Amazon rainforest",
}

# ──────────────────────────────────────────────────────────
#  Generic keyword lists (for type classification only)
# ──────────────────────────────────────────────────────────

PERSON_KEYWORDS: list[str] = [
    "who", "born", "discovered", "invented", "wrote", "painted",
    "scientist", "artist", "player", "singer", "actor", "politician",
    "composer", "philosopher", "physicist", "leader", "footballer",
    "person", "man", "woman", "biography", "life", "death", "died",
    "award", "nobel", "career", "childhood", "married", "famous for",
    "known for", "electricity",
]

PLACE_KEYWORDS: list[str] = [
    "where", "located", "location", "country", "city", "built",
    "tower", "wall", "temple", "mountain", "canyon", "pyramid",
    "monument", "landmark", "heritage", "architecture", "visit",
    "tourism", "ancient", "ruins", "structure", "building",
    "turkey", "france", "paris", "egypt", "india", "china",
    "rome", "italy", "peru",
]


def detect_entities(query: str) -> list[str]:
    """
    Detect specific entity names mentioned in the query.

    Returns a list of canonical entity names (deduplicated).
    Searches longest keywords first to avoid partial matches
    (e.g. 'nikola tesla' before 'tesla').
    """
    q = query.lower()
    found: set[str] = set()

    # Merge both dicts, search longest keys first
    all_entities = {**KNOWN_PEOPLE, **KNOWN_PLACES}
    sorted_keys = sorted(all_entities.keys(), key=len, reverse=True)

    for keyword in sorted_keys:
        if keyword in q:
            canonical = all_entities[keyword]
            if canonical not in found:
                found.add(canonical)
                # Remove the matched keyword to avoid double-matching
                # e.g. after matching "nikola tesla", don't also match "tesla"
                q = q.replace(keyword, " ", 1)

    return list(found)


def classify_query(query: str) -> str:
    """
    Classify a user query as targeting 'person', 'place', or 'both'.

    Args:
        query: the raw user question.

    Returns:
        One of 'person', 'place', 'both'.
    """
    q = query.lower()

    # Check entity name matches first
    person_entities = [e for kw, e in KNOWN_PEOPLE.items() if kw in q]
    place_entities = [e for kw, e in KNOWN_PLACES.items() if kw in q]

    # Check generic keywords
    has_person_kw = any(kw in q for kw in PERSON_KEYWORDS)
    has_place_kw = any(kw in q for kw in PLACE_KEYWORDS)

    has_person = bool(person_entities) or has_person_kw
    has_place = bool(place_entities) or has_place_kw

    if has_person and has_place:
        return "both"
    elif has_person:
        return "person"
    elif has_place:
        return "place"
    else:
        return "both"  # ambiguous → search everything
