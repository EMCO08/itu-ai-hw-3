"""
LLM Client — generates answers using a local Ollama model.

Default model: llama3.2:3b
System prompt enforces strict grounding: the LLM must answer ONLY from
the provided context chunks.  If the answer is not in the context it
must respond with "I don't know based on the available information."
"""

import logging
import requests

logger = logging.getLogger(__name__)

OLLAMA_GENERATE_URL = "http://localhost:11434/api/generate"
DEFAULT_MODEL = "llama3.2:3b"

SYSTEM_PROMPT = """You are a helpful assistant that answers questions strictly based on the provided context from Wikipedia.

Rules:
1. Answer ONLY based on the provided context chunks.
2. If the answer is not in the context, respond with: "I don't know based on the available information."
3. Do not hallucinate or add information not present in the context.
4. Be concise and accurate.
5. If asked to compare, address both subjects from the context.
"""


def generate_answer(
    query: str,
    context_chunks: list[dict],
    model: str = DEFAULT_MODEL,
    stream: bool = False,
) -> str:
    """
    Generate an answer grounded in the retrieved context chunks.

    Args:
        query:          the user's question.
        context_chunks: list of dicts with 'text' and 'metadata' keys
                        (as returned by Retriever.retrieve).
        model:          Ollama model name to use.
        stream:         if True, yield tokens as they arrive (not used in default UI).

    Returns:
        The generated answer string.
    """
    if not context_chunks:
        return "I don't know based on the available information."

    # Build the context block
    context_text = "\n\n---\n\n".join(
        f"Source: {c['metadata']['entity_name']} ({c['metadata']['entity_type']})\n{c['text']}"
        for c in context_chunks
    )

    prompt = f"""Context:
{context_text}

Question: {query}

Answer:"""

    try:
        response = requests.post(
            OLLAMA_GENERATE_URL,
            json={
                "model": model,
                "prompt": prompt,
                "system": SYSTEM_PROMPT,
                "stream": False,
            },
            timeout=300,
        )
        response.raise_for_status()
        return response.json()["response"]
    except requests.ConnectionError:
        logger.error("Cannot reach Ollama at %s — is it running?", OLLAMA_GENERATE_URL)
        return (
            "⚠️ Could not connect to Ollama. "
            "Please make sure Ollama is running (`ollama serve`)."
        )
    except Exception as exc:
        logger.error("LLM generation failed: %s", exc)
        return f"⚠️ Generation error: {exc}"


def list_ollama_models() -> list[str]:
    """Return a list of locally available Ollama model names."""
    try:
        resp = requests.get("http://localhost:11434/api/tags", timeout=5)
        resp.raise_for_status()
        models = resp.json().get("models", [])
        return [m["name"] for m in models]
    except Exception:
        return [DEFAULT_MODEL]
