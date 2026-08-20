# 📚 Production RAG

Ask questions across multiple PDFs and get answers grounded in your documents, with page-level source citations.

Built with **local embeddings** (sentence-transformers) for retrieval and **OpenAI** for grounded answer generation — retrieval stays free/local, generation quality stays high.

---

## How it works

```
PDF Upload
   │
   ▼
Text Extraction (per page)
   │
   ▼
Chunking (800 chars, 150 char overlap)
   │
   ▼
Embedding (sentence-transformers, local — all-MiniLM-L6-v2)
   │
   ▼
FAISS Vector Index (in-memory, cosine similarity)
   │
   ▼
User Query ──► Embed Query ──► Similarity Search ──► Top-K relevant chunks
   │
   ▼
OpenAI (gpt-4o-mini) generates answer strictly from retrieved chunks
   │
   ▼
Answer + Page Citations shown to user
```

If no chunk is relevant enough to the question, the app tells the user the answer isn't in the documents instead of guessing — this keeps answers grounded and avoids hallucination.

---

## Features

- 📎 Multi-PDF upload with incremental indexing
- 🔍 Semantic search (not just keyword matching) via embeddings
- 📄 Page-level citations for every answer
- 🚫 Hallucination guard — refuses to answer when the documents don't cover the question
- 💬 Chat-style interface with history
- ⚡ Local embeddings — no cost or API call for the retrieval step

---

## Tech Stack

| Component        | Tool                          |
|-------------------|-------------------------------|
| UI                | Streamlit                     |
| PDF parsing       | pypdf                         |
| Embeddings        | sentence-transformers (local) |
| Vector search     | FAISS                         |
| Answer generation | OpenAI API (gpt-4o-mini)      |

---

## Setup

### 1. Clone the repo

```bash
git clone https://github.com/<your-username>/production-rag.git
cd production-rag
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Set your OpenAI API key

Either enter it directly in the app sidebar at runtime, or set it as an environment variable so it's pre-filled:

```bash
export OPENAI_API_KEY="sk-..."      # Windows: set OPENAI_API_KEY=sk-...
```

### 5. Run the app

```bash
streamlit run app.py
```

Open the local URL Streamlit prints (usually `http://localhost:8501`).

---

## Usage

1. Upload one or more PDF files.
2. Wait for indexing to finish (first run downloads the embedding model, ~90MB, one-time).
3. Ask a question in the chat box.
4. Expand **📎 Sources** under any answer to see which document/page it came from.

---

## Project Structure

```
production-rag/
├── app.py            # Streamlit UI
├── rag_engine.py      # Core RAG pipeline: chunking, embeddings, retrieval, generation
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Possible Future Improvements

- Hybrid search (BM25 + embeddings) for better exact-keyword matching
- Cross-encoder re-ranking of retrieved chunks
- Persistent vector store (Qdrant/Chroma) instead of in-memory FAISS
- Streaming token-by-token answers
- Click-to-highlight exact source text in a PDF preview panel
- Evaluation pipeline (RAGAS) to measure retrieval precision/recall

---

## License

MIT
# Test comment for PR bot
# Test again 2
# Test again 3
# Test again 4
# Test again 5
# Test again 6
