# 📚 Wiki RAG — Local Wikipedia Retrieval-Augmented Generation System

> A fully local ChatGPT-like system that answers questions about famous people and places using Wikipedia data, ChromaDB vector search, and Ollama LLM — **zero external API calls**.

🎬 **Demo Video:** [Watch on YouTube](https://youtu.be/h9h4yvWFlkg)

---

## 📋 Table of Contents

1. [Project Overview](#project-overview)
2. [Architecture](#architecture)
3. [Prerequisites](#prerequisites)
4. [Installation](#installation)
5. [Running the Local Models](#running-the-local-models)
6. [Data Ingestion](#data-ingestion)
7. [Starting the Application](#starting-the-application)
8. [Example Queries](#example-queries)
9. [Design Decisions](#design-decisions)
10. [Project Structure](#project-structure)
11. [Limitations & Future Work](#limitations--future-work)

---

## Project Overview

This project implements a **Retrieval-Augmented Generation (RAG)** pipeline that:

1. **Fetches** Wikipedia articles for 20 famous people and 20 famous places
2. **Chunks** articles into overlapping 500-word windows (100-word overlap)
3. **Embeds** chunks locally using Ollama `nomic-embed-text`
4. **Stores** vectors in ChromaDB with metadata (entity name, type, URL)
5. **Stores** raw text in SQLite for persistence and idempotent re-runs
6. **Classifies** queries as person / place / both using keyword rules
7. **Retrieves** relevant chunks from ChromaDB with metadata filtering
8. **Generates** grounded answers using Ollama `llama3.2:3b`
9. **Presents** a Streamlit chat interface with source viewer

**Key constraint:** Everything runs on localhost — no OpenAI, Anthropic, or any external LLM API.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                      STREAMLIT CHAT UI                         │
│  [User Question] → [Query Classifier] → [Retriever] → [LLM]  │
└─────────────┬──────────────────────────────────┬───────────────┘
              │                                  │
              ▼                                  ▼
┌──────────────────────┐            ┌──────────────────────┐
│      ChromaDB        │            │       Ollama         │
│  (Vector Store)      │            │  llama3.2:3b (gen)   │
│  wiki_rag collection │            │  nomic-embed (embed) │
└──────────┬───────────┘            └──────────────────────┘
           │
           │  Ingestion Pipeline
           │
┌──────────▼───────────────────────────────────────────────┐
│  Wikipedia API  →  SQLite  →  Chunker  →  Embedder      │
│  (fetch text)     (store)    (500w/100o)  (vectorize)    │
└──────────────────────────────────────────────────────────┘
```

**Data Flow:**

1. **Ingestion:** Wikipedia → SQLite (raw text) → Chunker → Embedder → ChromaDB
2. **Query:** User question → Query Classifier → ChromaDB retrieval → LLM generation → Response

---

## Prerequisites

- **Python 3.10+**
- **Ollama** installed and running — [Download Ollama](https://ollama.com/download)
- ~4 GB disk space for models

---

## Installation

```bash
# 1. Clone the repository
git clone <repo-url>
cd wiki-rag

# 2. Create and activate a virtual environment
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## Running the Local Models

Before ingestion and querying, pull the required Ollama models:

```bash
# Embedding model
ollama pull nomic-embed-text

# LLM for answer generation
ollama pull llama3.2:3b
```

Make sure Ollama is running:

```bash
ollama serve
```

---

## Data Ingestion

Run the ingestion pipeline to fetch Wikipedia articles, chunk them, and store embeddings:

```bash
# Ingest all 40 entities (20 people + 20 places)
python scripts/run_ingestion.py
```

To ingest a single entity:

```bash
python scripts/run_ingestion.py --entity "Albert Einstein" --type person
```

**The pipeline is idempotent** — running it again will skip already-ingested entities.

Expected output:

```
============================================================
  Wikipedia RAG — Ingestion Pipeline
  Entities to process: 40
============================================================

Ingesting: 100%|██████████████████████| 40/40 [02:30<00:00]

============================================================
  Ingestion Complete!
  ✅ Ingested: 40
  ⏭️  Skipped:  0
  ❌ Errors:   0

  SQLite entities: 40
  ChromaDB docs:   ~800
============================================================
```

---

## Starting the Application

```bash
streamlit run app/streamlit_app.py
```

The app opens at `http://localhost:8501`. The sidebar shows:
- Model selector (Ollama models)
- Chunk count slider (1-10)
- Database statistics
- Reset chat button
- List of ingested entities

---

## Example Queries

| Query | Expected Behavior |
|---|---|
| "Who was Albert Einstein and what is he known for?" | Returns info from Einstein chunks |
| "What did Marie Curie discover?" | Discusses radium/polonium from Curie chunks |
| "Compare Lionel Messi and Cristiano Ronaldo" | Retrieves chunks from both players |
| "Where is the Eiffel Tower located?" | Returns Paris/France from Eiffel Tower chunks |
| "What was the Colosseum used for?" | Discusses gladiatorial events |
| "Which famous place is located in Turkey?" | Should mention Hagia Sophia |
| "Which person is associated with electricity?" | Should mention Nikola Tesla |
| "Who is the president of Mars?" | Returns "I don't know based on the available information." |
| "Tell me about John Doe" | Returns "I don't know based on the available information." |

---

## Design Decisions

### Why Option B (Single Collection with Metadata Filtering)?

- **Simpler management:** One collection instead of separate person/place stores
- **Native support:** ChromaDB supports `where` filters natively — no performance penalty
- **Extensible:** Adding new entity types (e.g., "event", "organization") requires only new metadata values, not new collections

### Why 500-word chunks with 100-word overlap?

- **500 words** provides enough context for the LLM to generate coherent answers
- **100-word overlap (20%)** ensures information at chunk boundaries isn't lost
- Wikipedia articles average 3,000-10,000 words → produces 8-25 chunks per entity, balancing granularity and retrieval quality

### Why keyword-based classification?

- **Zero latency:** No LLM call needed for classification
- **Deterministic:** Same query always produces the same classification
- **Sufficient:** For 40 known entities, keyword matching is highly effective
- **Fallback to "both":** Ambiguous queries search everything, preventing missed results

### Why Ollama with fallback to sentence-transformers?

- **Primary (Ollama nomic-embed-text):** Keeps everything in the Ollama ecosystem, consistent local-first approach
- **Fallback (sentence-transformers):** Ensures the system works even without Ollama, useful for development/testing

---

## Project Structure

```
wiki-rag/
├── README.md                    ← This file
├── product_prd.md               ← Product Requirements Document
├── recommendation.md            ← Production deployment recommendations
├── requirements.txt             ← Python dependencies
├── .gitignore
│
├── ingest/                      ← Data ingestion pipeline
│   ├── __init__.py
│   ├── wikipedia_fetcher.py     ← Fetches Wikipedia articles
│   ├── chunker.py               ← Sliding window text chunker
│   └── embedder.py              ← Embedding + ChromaDB storage
│
├── retrieval/                   ← Query processing
│   ├── __init__.py
│   ├── query_classifier.py      ← Keyword-based person/place classifier
│   └── retriever.py             ← ChromaDB vector search
│
├── generation/                  ← Answer generation
│   ├── __init__.py
│   └── llm_client.py            ← Ollama LLM client
│
├── database/                    ← Persistent storage
│   ├── __init__.py
│   └── sqlite_manager.py        ← SQLite CRUD operations
│
├── app/                         ← User interface
│   ├── __init__.py
│   └── streamlit_app.py         ← Streamlit chat interface
│
├── scripts/                     ← Automation scripts
│   └── run_ingestion.py         ← Full ingestion pipeline
│
└── data/                        ← Data directory (gitignored)
    ├── .gitkeep
    ├── wiki_rag.db              ← SQLite database (generated)
    └── chroma_db/               ← ChromaDB files (generated)
```

---

## Limitations & Future Work

- **Query classification** is keyword-based — an LLM-based classifier would handle edge cases better
- **No semantic caching** — repeated queries re-run the full pipeline
- **Single language** — only English Wikipedia is supported
- **No re-ranking** — retrieved chunks are used in distance order without cross-encoder re-ranking
- **Fixed chunk size** — adaptive chunking based on section boundaries could improve quality

See [recommendation.md](recommendation.md) for production deployment recommendations.

---

*Built for BLG483E HW3 — Local Wikipedia RAG System*
