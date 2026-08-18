"""
rag_engine.py
Core RAG pipeline: PDF -> chunks -> embeddings -> FAISS index -> retrieval -> LLM answer.

Embeddings: sentence-transformers (local, free)
Generation: OpenAI API
Vector store: FAISS (in-memory, per-session)
"""

import re
import numpy as np
import faiss
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from openai import OpenAI   # Groq uses an OpenAI-compatible API, so the same client works


# ============================================================
# CONFIG
# ============================================================

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"   # small, fast, good quality, local
CHUNK_SIZE = 800                             # characters per chunk
CHUNK_OVERLAP = 150                          # overlap between chunks
TOP_K = 5                                    # chunks retrieved per query
GENERATION_MODEL = "openai/gpt-oss-120b"     # Groq's current flagship free model
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
MIN_SIMILARITY = 0.25                        # below this, treat as "not found"


# ============================================================
# LAZY-LOADED SINGLETONS
# (loading the embedding model is expensive - do it once)
# ============================================================

_embedder = None


def get_embedder():
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _embedder


# ============================================================
# PDF -> TEXT
# ============================================================

def extract_pages(uploaded_file):
    """Returns list of {page: int, text: str}"""
    reader = PdfReader(uploaded_file)
    pages = []
    for page_number, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""
        text = re.sub(r"\s+", " ", text).strip()
        pages.append({"page": page_number, "text": text})
    return pages


# ============================================================
# CHUNKING (character-based, with overlap, page-aware)
# ============================================================

def chunk_pages(pages, doc_name, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """
    Splits each page's text into overlapping chunks.
    Keeps page number attached to every chunk for citation.
    Returns list of dicts: {text, page, doc_name}
    """
    chunks = []

    for page in pages:
        text = page["text"]
        if not text:
            continue

        start = 0
        while start < len(text):
            end = start + chunk_size
            chunk_text = text[start:end].strip()

            if chunk_text:
                chunks.append({
                    "text": chunk_text,
                    "page": page["page"],
                    "doc_name": doc_name
                })

            if end >= len(text):
                break

            start = end - overlap  # move forward with overlap

    return chunks


# ============================================================
# EMBEDDING + FAISS INDEX
# ============================================================

def build_index(all_chunks):
    """
    Takes list of chunk dicts (from one or more PDFs).
    Returns (faiss_index, chunk_list) - chunk_list order matches index order.
    """
    if not all_chunks:
        return None, []

    embedder = get_embedder()
    texts = [c["text"] for c in all_chunks]

    embeddings = embedder.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,   # so we can use inner product = cosine similarity
        show_progress_bar=False
    )

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)  # inner product on normalized vectors = cosine sim
    index.add(embeddings.astype("float32"))

    return index, all_chunks


def retrieve(index, chunk_list, query, top_k=TOP_K):
    """
    Embeds the query, searches FAISS, returns top_k chunks with similarity scores.
    """
    if index is None or not chunk_list:
        return []

    embedder = get_embedder()
    query_vec = embedder.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True
    ).astype("float32")

    scores, indices = index.search(query_vec, min(top_k, len(chunk_list)))

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue
        chunk = chunk_list[idx]
        results.append({
            "text": chunk["text"],
            "page": chunk["page"],
            "doc_name": chunk["doc_name"],
            "score": float(score)
        })

    return results


# ============================================================
# GENERATION (OpenAI)
# ============================================================

SYSTEM_PROMPT = """You are a precise document Q&A assistant.

Rules:
- Answer ONLY using the provided context chunks. Do not use outside knowledge.
- If the answer is not present in the context, say clearly: "This information isn't available in the uploaded documents."
- Keep answers concise and well-structured (use bullet points if listing multiple items).
- Do not mention "context" or "chunks" in your answer - just answer naturally, as if you read the document.
"""


def build_context_block(retrieved_chunks):
    """Formats retrieved chunks into a labeled context block for the prompt."""
    blocks = []
    for i, chunk in enumerate(retrieved_chunks, start=1):
        blocks.append(
            f"[Source {i} | {chunk['doc_name']} | Page {chunk['page']}]\n{chunk['text']}"
        )
    return "\n\n".join(blocks)


def generate_answer(client, query, retrieved_chunks, model=GENERATION_MODEL):
    """
    Calls OpenAI with the retrieved context and returns the generated answer text.
    `client` is an already-constructed OpenAI() client (API key handled by caller).
    """
    if not retrieved_chunks:
        return "This information isn't available in the uploaded documents."

    context = build_context_block(retrieved_chunks)

    user_prompt = f"""Context from documents:

{context}

---

Question: {query}

Answer based only on the context above."""

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.1,   # low temperature - we want grounded, factual answers
        max_tokens=800
    )

    return response.choices[0].message.content.strip()


# ============================================================
# FULL PIPELINE (convenience wrapper)
# ============================================================

def answer_question(client, index, chunk_list, query, top_k=TOP_K):
    """
    Full RAG call: retrieve -> check relevance -> generate.
    Returns dict: {answer, sources: [{doc_name, page, score}], grounded: bool}
    """
    retrieved = retrieve(index, chunk_list, query, top_k=top_k)

    # filter out weakly-relevant chunks so the LLM isn't fed noise
    strong_matches = [r for r in retrieved if r["score"] >= MIN_SIMILARITY]

    if not strong_matches:
        return {
            "answer": "This information isn't available in the uploaded documents.",
            "sources": [],
            "grounded": False
        }

    answer_text = generate_answer(client, query, strong_matches)

    sources = [
        {"doc_name": r["doc_name"], "page": r["page"], "score": round(r["score"], 3)}
        for r in strong_matches
    ]

    return {
        "answer": answer_text,
        "sources": sources,
        "grounded": True
    }
