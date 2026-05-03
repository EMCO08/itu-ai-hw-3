# BLG483E – HW3: Local Wikipedia RAG System
## Product Requirements Document (PRD)

> **Bu dosya Claude Code'un proje boyunca başvuru kaynağıdır. Hiçbir gereksinimi atlama.**

---

## 1. Proje Özeti

Tamamen yerel çalışan (localhost), Wikipedia verilerini kullanan bir RAG (Retrieval-Augmented Generation) sistemi inşa et. Sistem; veri yükleme, embedding, vektör arama ve yerel LLM ile cevap üretme adımlarını kapsayan uçtan uca bir AI uygulamasıdır.

**Temel kural:** Harici LLM API kullanma. Her şey local çalışacak.

---

## 2. Teknoloji Yığını (Kesin)

| Katman | Araç |
|---|---|
| Dil | Python 3.10+ |
| LLM | Ollama – `llama3.2:3b` (birincil), `phi3` veya `mistral` (opsiyonel karşılaştırma) |
| Embedding | `nomic-embed-text` via Ollama **veya** `sentence-transformers` (all-MiniLM-L6-v2) |
| Vektör DB | ChromaDB |
| İlişkisel DB | SQLite |
| UI | Streamlit (tercih) **veya** CLI |
| Veri Kaynağı | Wikipedia Python kütüphanesi (`wikipedia-api` veya `wikipedia`) |

---

## 3. Klasör Yapısı

Projeyi aşağıdaki yapıda oluştur:

```
wiki-rag/
├── README.md
├── product_prd.md          ← Bu dosyanın kopyası
├── recommendation.md
├── requirements.txt
├── .gitignore
│
├── ingest/
│   ├── __init__.py
│   ├── wikipedia_fetcher.py   # Wikipedia'dan ham metin çeker
│   ├── chunker.py             # Metni parçalara böler
│   └── embedder.py            # Embedding üretir ve Chroma'ya kaydeder
│
├── retrieval/
│   ├── __init__.py
│   ├── query_classifier.py    # Sorgu tipi tespiti (person/place/both)
│   └── retriever.py           # Chroma'dan alakalı chunk getirir
│
├── generation/
│   ├── __init__.py
│   └── llm_client.py          # Ollama ile cevap üretir
│
├── database/
│   ├── __init__.py
│   └── sqlite_manager.py      # Ham metinleri ve meta verileri saklar
│
├── app/
│   ├── __init__.py
│   └── streamlit_app.py       # Ana Streamlit arayüzü
│
├── scripts/
│   └── run_ingestion.py       # Tüm ingestion pipeline'ını çalıştırır
│
└── data/
    └── chroma_db/             # ChromaDB dosyaları (git'e ekleme)
```

---

## 4. Veri Gereksinimleri

### 4.1 Zorunlu Varlıklar

**İnsanlar (en az 20, bunlar dahil olmalı):**
- Albert Einstein, Marie Curie, Leonardo da Vinci, William Shakespeare
- Ada Lovelace, Nikola Tesla, Lionel Messi, Cristiano Ronaldo
- Taylor Swift, Frida Kahlo
- + 10 kişi daha (serbest seçim – çeşitli alanlardan seç: bilim, sanat, spor, politika)

**Yerler (en az 20, bunlar dahil olmalı):**
- Eiffel Tower, Great Wall of China, Taj Mahal, Grand Canyon
- Machu Picchu, Colosseum, Hagia Sophia, Statue of Liberty
- Pyramids of Giza, Mount Everest
- + 10 yer daha (serbest seçim)

### 4.2 Veri Toplama Stratejisi

```python
# wikipedia_fetcher.py temel mantığı
import wikipediaapi

wiki = wikipediaapi.Wikipedia(
    language='en',
    extract_format=wikipediaapi.ExtractFormat.WIKI,
    user_agent='BLG483E-RAG/1.0'
)

def fetch_page(title: str) -> dict:
    page = wiki.page(title)
    if not page.exists():
        raise ValueError(f"Page not found: {title}")
    return {
        "title": page.title,
        "text": page.text,
        "url": page.fullurl,
        "summary": page.summary
    }
```

Ham metni SQLite'a kaydet, sonra chunk'la.

---

## 5. Chunking Stratejisi

**Seçilen yöntem:** Overlap'li sabit boyutlu chunk (sliding window)

```python
# chunker.py temel mantığı
def chunk_text(text: str, chunk_size: int = 500, overlap: int = 100) -> list[str]:
    """
    500 kelimelik pencere, 100 kelime overlap.
    Büyük dökümanlar için tasarlandı.
    Paragraf sınırlarına saygı göster (mümkünse).
    """
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        if end == len(words):
            break
        start += chunk_size - overlap
    return chunks
```

**Neden bu yöntem?** Büyük dokümanlarda bağlamı korur, çakışan pencereler sayesinde chunk sınırında kesilen bilgi kaybolmaz. PRD'de açıkla.

---

## 6. Embedding ve Vektör Depolama

### 6.1 Seçilen Mimari: Option B – Tek Vektör Store, Metadata ile Filtreleme

**Gerekçe:** Tek collection yönetimi daha basittir, metadata filtreleme Chroma'da native desteklenir, ileriye dönük genişletme (yeni entity tipleri) daha kolaydır.

```python
# embedder.py temel mantığı
import chromadb
from chromadb.utils import embedding_functions

# Ollama embedding function
class OllamaEmbeddingFunction(chromadb.EmbeddingFunction):
    def __call__(self, texts):
        # Ollama API'ye istek at: POST http://localhost:11434/api/embeddings
        # model: nomic-embed-text
        ...

client = chromadb.PersistentClient(path="./data/chroma_db")
collection = client.get_or_create_collection(
    name="wiki_rag",
    embedding_function=OllamaEmbeddingFunction()
)

# Metadata şeması
metadata = {
    "entity_name": "Albert Einstein",
    "entity_type": "person",      # "person" | "place"
    "chunk_index": 0,
    "source_url": "https://...",
    "ingested_at": "2024-01-01T00:00:00"
}
```

### 6.2 SQLite Şeması

```sql
CREATE TABLE entities (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    type TEXT NOT NULL,          -- 'person' | 'place'
    wikipedia_url TEXT,
    raw_text TEXT,
    summary TEXT,
    ingested_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    entity_id INTEGER REFERENCES entities(id),
    chunk_index INTEGER,
    chunk_text TEXT,
    chroma_id TEXT               -- ChromaDB'deki ID ile eşleşme
);
```

---

## 7. Query Classification (Sorgu Sınıflandırma)

**Yöntem:** Kural tabanlı keyword eşleştirme (basit ama etkili)

```python
# query_classifier.py
PERSON_KEYWORDS = [
    "who", "born", "discovered", "invented", "wrote", "painted",
    "scientist", "artist", "player", "singer", "actor", "politician",
    "einstein", "curie", "tesla", "shakespeare", "messi", "ronaldo",
    "swift", "kahlo", "lovelace", "vinci"
    # + tüm ingeste edilen kişi isimleri
]

PLACE_KEYWORDS = [
    "where", "located", "country", "city", "tower", "wall", "temple",
    "mountain", "canyon", "pyramid", "colosseum", "machu", "taj",
    "eiffel", "everest", "hagia", "statue", "liberty", "grand"
    # + tüm ingeste edilen yer isimleri
]

def classify_query(query: str) -> str:
    """Returns: 'person', 'place', or 'both'"""
    query_lower = query.lower()
    has_person = any(kw in query_lower for kw in PERSON_KEYWORDS)
    has_place = any(kw in query_lower for kw in PLACE_KEYWORDS)
    
    if has_person and has_place:
        return "both"
    elif has_person:
        return "person"
    elif has_place:
        return "place"
    else:
        return "both"  # belirsizse her ikisinde de ara
```

---

## 8. Retrieval

```python
# retriever.py
def retrieve(query: str, n_results: int = 5) -> list[dict]:
    entity_type = classify_query(query)
    
    where_filter = {}
    if entity_type != "both":
        where_filter = {"entity_type": {"$eq": entity_type}}
    
    results = collection.query(
        query_texts=[query],
        n_results=n_results,
        where=where_filter if where_filter else None,
        include=["documents", "metadatas", "distances"]
    )
    
    return [
        {
            "text": doc,
            "metadata": meta,
            "distance": dist
        }
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0]
        )
    ]
```

---

## 9. Cevap Üretme (Generation)

```python
# llm_client.py
import requests

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "llama3.2:3b"

SYSTEM_PROMPT = """You are a helpful assistant that answers questions strictly based on the provided context from Wikipedia.

Rules:
1. Answer ONLY based on the provided context chunks.
2. If the answer is not in the context, respond with: "I don't know based on the available information."
3. Do not hallucinate or add information not present in the context.
4. Be concise and accurate.
5. If asked to compare, address both subjects from the context.
"""

def generate_answer(query: str, context_chunks: list[dict]) -> str:
    context_text = "\n\n---\n\n".join([
        f"Source: {c['metadata']['entity_name']} ({c['metadata']['entity_type']})\n{c['text']}"
        for c in context_chunks
    ])
    
    prompt = f"""Context:
{context_text}

Question: {query}

Answer:"""
    
    response = requests.post(OLLAMA_URL, json={
        "model": MODEL,
        "prompt": prompt,
        "system": SYSTEM_PROMPT,
        "stream": False
    })
    
    return response.json()["response"]
```

---

## 10. Streamlit Arayüzü

`app/streamlit_app.py` şu özellikleri içermeli:

- **Chat arayüzü:** `st.chat_message` ile ChatGPT benzeri görünüm
- **Soru sorma:** `st.chat_input`
- **Cevap gösterme:** Markdown destekli
- **Kaynak chunk'ları:** `st.expander` içinde göster (opsiyonel toggle)
- **Sohbet geçmişi:** `st.session_state.messages` ile oturumda tut
- **Reset butonu:** Sohbet geçmişini temizle
- **Sidebar:**
  - Model seçimi (dropdown)
  - Kaç chunk getirileceği (slider, 1-10)
  - Sistem durumu (ChromaDB kaydı sayısı, ingest edilen entity sayısı)
  - "Re-ingest Data" butonu

### Streamlit başlatma:
```bash
streamlit run app/streamlit_app.py
```

---

## 11. Ingestion Pipeline

`scripts/run_ingestion.py` şunları yapmalı:

1. Wikipedia'dan tüm entity'leri çek
2. Her entity'nin ham metnini SQLite'a kaydet
3. Metni chunk'lara böl
4. Her chunk için embedding üret
5. ChromaDB'ye kaydet (metadata ile)
6. İlerleme çubuğu göster (`tqdm`)
7. Hata yönetimi: başarısız entity'leri logla, pipeline'ı durdurma
8. İdempotent ol: zaten ingest edilmiş entity'leri tekrar ekleme

```bash
python scripts/run_ingestion.py
# veya belirli entity:
python scripts/run_ingestion.py --entity "Albert Einstein" --type person
```

---

## 12. Test Senaryoları

Sistem şu sorulara doğru cevap vermeli:

### Başarılı Sorgular
```
"Who was Albert Einstein and what is he known for?"
"What did Marie Curie discover?"
"Why is Nikola Tesla famous?"
"Compare Lionel Messi and Cristiano Ronaldo"
"Where is the Eiffel Tower located?"
"What was the Colosseum used for?"
"Which famous place is located in Turkey?"
"Which person is associated with electricity?"
"Compare Albert Einstein and Nikola Tesla"
```

### Başarısız Sorgular (I don't know demeli)
```
"Who is the president of Mars?"
"Tell me about John Doe"
```

---

## 13. README.md İçeriği (Zorunlu Bölümler)

README şu bölümleri **mutlaka** içermeli:

1. **Project Overview** – Ne inşa edildi, kısaca
2. **Architecture** – Akış diyagramı (ASCII veya Mermaid)
3. **Prerequisites** – Python sürümü, Ollama kurulumu
4. **Installation** – `pip install -r requirements.txt`
5. **Running the Local Model** – `ollama pull llama3.2:3b`, `ollama pull nomic-embed-text`
6. **Data Ingestion** – `python scripts/run_ingestion.py`
7. **Starting the Application** – `streamlit run app/streamlit_app.py`
8. **Example Queries** – En az 5 örnek
9. **Design Decisions** – Neden Option B, neden bu chunk boyutu vb.
10. **Demo Video** – Link

---

## 14. recommendation.md İçeriği

Production'a geçiş için öneriler:

- Vektör DB: Pinecone / Weaviate / pgvector
- LLM: OpenAI GPT-4 / Anthropic Claude API
- Embedding: OpenAI text-embedding-3-small
- Ölçekleme: Docker + Kubernetes
- Monitoring: LangSmith / Arize Phoenix
- Caching: Redis semantic cache
- Auth: OAuth2
- CI/CD: GitHub Actions

---

## 15. Değerlendirme Kriterleri (Hoca Beklentileri)

| Kriter | Ağırlık | Notlar |
|---|---|---|
| Functionality & Correctness | Yüksek | Sistem çalışmalı, sorular cevaplanmalı |
| Quality of Retrieval & Answers | Yüksek | Alakasız chunk getirme cezalandırılır |
| Architectural Sensibility | Orta | Neden bu kararları aldığını açıkla |
| Understanding of Tradeoffs | Orta | README ve demo'da belirt |
| Demo Clarity | Orta | 5 dakika, akıcı, tüm özellikleri göster |

---

## 16. Demo Video Planı (5 Dakika)

1. **0:00-0:30** – Repo ve proje yapısını göster
2. **0:30-1:30** – Ingestion pipeline'ını çalıştır (canlı veya kaydedilmiş)
3. **1:30-3:30** – Streamlit UI'da canlı Q&A (en az 5 farklı sorgu tipi)
4. **3:30-4:30** – Teknik kararları açıkla (model seçimi, chunk boyutu, Option B)
5. **4:30-5:00** – Limitasyonlar ve gelecek iyileştirmeler

---

## 17. .gitignore

```
data/chroma_db/
data/sqlite/
__pycache__/
*.pyc
.env
*.db
.DS_Store
venv/
```

---

## 18. requirements.txt (Minimum)

```
wikipedia-api>=0.6.0
chromadb>=0.4.0
streamlit>=1.28.0
requests>=2.31.0
tqdm>=4.65.0
sqlite3  # stdlib
python-dotenv>=1.0.0
sentence-transformers>=2.2.0  # fallback embedding
```

---

*Son güncelleme: BLG483E HW3 – Tüm gereksinimler bu belgede.*
