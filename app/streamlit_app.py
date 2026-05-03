"""
Streamlit Chat App — ChatGPT-like interface for the Wikipedia RAG system.

Features:
  - st.chat_message / st.chat_input for conversational UI
  - st.expander to show retrieved source chunks
  - st.session_state.messages for chat history
  - Sidebar: model selector, n_results slider, DB stats, Reset button
"""

import os
import sys

import streamlit as st

# Ensure the project root is importable
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from retrieval.retriever import Retriever
from generation.llm_client import generate_answer, list_ollama_models, DEFAULT_MODEL
from database.sqlite_manager import SQLiteManager

# ──────────────────────────────────────────────────────────
#  Page Config
# ──────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Wiki RAG — Local Wikipedia Q&A",
    page_icon="📚",
    layout="wide",
)

# ──────────────────────────────────────────────────────────
#  Cached resources (singleton per session)
# ──────────────────────────────────────────────────────────

@st.cache_resource
def get_retriever():
    return Retriever()

@st.cache_resource
def get_db():
    return SQLiteManager()

# ──────────────────────────────────────────────────────────
#  Sidebar
# ──────────────────────────────────────────────────────────

with st.sidebar:
    st.title("⚙️ Settings")
    st.markdown("---")

    # Model selector
    available_models = list_ollama_models()
    if DEFAULT_MODEL not in available_models:
        available_models.insert(0, DEFAULT_MODEL)
    selected_model = st.selectbox(
        "🤖 LLM Model",
        options=available_models,
        index=0,
        help="Select which Ollama model to use for answer generation.",
    )

    st.markdown("---")

    # Number of chunks slider
    n_results = st.slider(
        "📄 Chunks to retrieve",
        min_value=1,
        max_value=10,
        value=5,
        help="How many context chunks to retrieve from ChromaDB.",
    )

    st.markdown("---")

    # Database stats
    st.subheader("📊 Database Stats")
    db = get_db()
    retriever = get_retriever()

    entity_count = db.get_entity_count()
    chunk_count = db.get_chunk_count()
    chroma_count = retriever.get_collection_count()

    col1, col2 = st.columns(2)
    col1.metric("Entities", entity_count)
    col2.metric("SQLite Chunks", chunk_count)
    st.metric("ChromaDB Docs", chroma_count)

    st.markdown("---")

    # Reset chat button
    if st.button("🗑️ Reset Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    # Show ingested entities
    with st.expander("📋 Ingested Entities"):
        entities = db.get_all_entities()
        if entities:
            for e in entities:
                icon = "👤" if e["type"] == "person" else "🏛️"
                st.write(f"{icon} {e['name']}")
        else:
            st.warning("No entities ingested yet. Run the ingestion script first.")

# ──────────────────────────────────────────────────────────
#  Main Chat Area
# ──────────────────────────────────────────────────────────

st.title("📚 Wiki RAG — Local Wikipedia Q&A")
st.caption("Ask questions about famous people and places. Powered by local LLM + ChromaDB.")

# Initialise chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display existing messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

        # Show source chunks if available
        if msg.get("sources"):
            with st.expander("📖 Source Chunks", expanded=False):
                for i, src in enumerate(msg["sources"], 1):
                    meta = src["metadata"]
                    st.markdown(
                        f"**Chunk {i}** — *{meta['entity_name']}* "
                        f"({meta['entity_type']}) | "
                        f"Distance: {src['distance']:.4f}"
                    )
                    st.text(src["text"][:500] + ("..." if len(src["text"]) > 500 else ""))
                    st.markdown("---")

# Chat input
if prompt := st.chat_input("Ask about a famous person or place..."):
    # Display user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Retrieve + Generate
    with st.chat_message("assistant"):
        with st.spinner("Searching knowledge base..."):
            retriever = get_retriever()
            chunks = retriever.retrieve(query=prompt, n_results=n_results)

        with st.spinner("Generating answer..."):
            answer = generate_answer(
                query=prompt,
                context_chunks=chunks,
                model=selected_model,
            )

        st.markdown(answer)

        # Show source chunks
        if chunks:
            with st.expander("📖 Source Chunks", expanded=False):
                for i, src in enumerate(chunks, 1):
                    meta = src["metadata"]
                    st.markdown(
                        f"**Chunk {i}** — *{meta['entity_name']}* "
                        f"({meta['entity_type']}) | "
                        f"Distance: {src['distance']:.4f}"
                    )
                    st.text(src["text"][:500] + ("..." if len(src["text"]) > 500 else ""))
                    st.markdown("---")

    # Save assistant message with sources
    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": chunks,
    })
