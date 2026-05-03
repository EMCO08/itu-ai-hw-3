"""
Text Chunker — splits raw text into overlapping fixed-size windows.

Uses a sliding window approach:
  - chunk_size = 500 words (default)
  - overlap    = 100 words (default)

The overlap ensures that information spanning a chunk boundary is preserved
in at least one chunk, improving retrieval quality.
"""


def chunk_text(
    text: str,
    chunk_size: int = 500,
    overlap: int = 100,
) -> list[str]:
    """
    Split *text* into word-based chunks with overlap.

    Args:
        text:       the raw text to chunk.
        chunk_size: number of words per chunk.
        overlap:    number of words shared between consecutive chunks.

    Returns:
        A list of chunk strings.
    """
    if not text or not text.strip():
        return []

    words = text.split()
    if not words:
        return []

    chunks: list[str] = []
    start = 0

    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk = " ".join(words[start:end])
        chunks.append(chunk)

        # If we've reached the end, stop
        if end == len(words):
            break

        start += chunk_size - overlap

    return chunks


def chunk_entity(
    raw_text: str,
    entity_name: str,
    entity_type: str,
    source_url: str,
    chunk_size: int = 500,
    overlap: int = 100,
) -> list[dict]:
    """
    High-level helper: chunk text and attach metadata for each chunk.

    Returns a list of dicts, each with:
        text, entity_name, entity_type, chunk_index, source_url
    """
    texts = chunk_text(raw_text, chunk_size, overlap)
    return [
        {
            "text": t,
            "entity_name": entity_name,
            "entity_type": entity_type,
            "chunk_index": i,
            "source_url": source_url,
        }
        for i, t in enumerate(texts)
    ]
