import os
import streamlit as st
from openai import OpenAI

from rag_engine import (
    extract_pages,
    chunk_pages,
    build_index,
    answer_question,
    GROQ_BASE_URL,
)


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Production RAG",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# SESSION STATE
# ============================================================

defaults = {
    "index": None,
    "chunk_list": [],
    "processed_files": [],   # names of PDFs already indexed
    "messages": [],          # chat history: [{role, content, sources}]
    "groq_key": os.environ.get("GROQ_API_KEY", ""),
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:
    st.markdown("### 📚 Production RAG")
    st.caption("Semantic search + LLM answers with citations")

    st.divider()

    api_key_input = st.text_input(
        "Groq API Key",
        type="password",
        value=st.session_state.groq_key,
        help="Get a free key at console.groq.com/keys. Used only for this session, not stored."
    )
    st.session_state.groq_key = api_key_input

    st.divider()

    st.markdown("**Uploaded PDFs**")
    if st.session_state.processed_files:
        for name in st.session_state.processed_files:
            st.markdown(f"- {name}")
    else:
        st.caption("No PDFs uploaded yet.")

    st.divider()

    if st.button("🗑️ Clear all data", use_container_width=True):
        for key in defaults:
            st.session_state[key] = defaults[key]
        st.rerun()


# ============================================================
# HERO
# ============================================================

st.markdown("## 📚 Production RAG")
st.caption("Upload PDFs, ask questions, get answers grounded in your documents with page-level citations.")

st.divider()


# ============================================================
# UPLOAD
# ============================================================

uploaded_files = st.file_uploader(
    "Upload your PDF files",
    type=["pdf"],
    accept_multiple_files=True,
    help="Max 200MB per file"
)

if uploaded_files:
    new_files = [
        f for f in uploaded_files
        if f.name not in st.session_state.processed_files
    ]

    if new_files:
        with st.spinner(f"Processing {len(new_files)} new PDF(s) — extracting, chunking, embedding..."):
            all_chunks = list(st.session_state.chunk_list)

            for f in new_files:
                pages = extract_pages(f)
                chunks = chunk_pages(pages, doc_name=f.name)
                all_chunks.extend(chunks)
                st.session_state.processed_files.append(f.name)

            index, chunk_list = build_index(all_chunks)
            st.session_state.index = index
            st.session_state.chunk_list = chunk_list

        st.success(f"Indexed {len(new_files)} new PDF(s). Total chunks: {len(st.session_state.chunk_list)}")


# ============================================================
# CHAT
# ============================================================

st.divider()

if not st.session_state.chunk_list:
    st.info("👆 Upload a PDF to get started.")
elif not st.session_state.groq_key:
    st.warning("🔑 Enter your Groq API key in the sidebar to start asking questions.")
else:
    # render existing chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander("📎 Sources"):
                    for s in msg["sources"]:
                        st.caption(f"**{s['doc_name']}** · Page {s['page']} · relevance {s['score']}")

    question = st.chat_input("Ask a question about your documents...")

    if question:
        st.session_state.messages.append({"role": "user", "content": question, "sources": None})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Searching documents and generating answer..."):
                try:
                    client = OpenAI(api_key=st.session_state.groq_key, base_url=GROQ_BASE_URL)
                    result = answer_question(
                        client,
                        st.session_state.index,
                        st.session_state.chunk_list,
                        question
                    )
                    st.markdown(result["answer"])

                    if result["sources"]:
                        with st.expander("📎 Sources"):
                            for s in result["sources"]:
                                st.caption(f"**{s['doc_name']}** · Page {s['page']} · relevance {s['score']}")

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": result["answer"],
                        "sources": result["sources"]
                    })

                except Exception as e:
                    error_msg = f"Something went wrong: {e}"
                    st.error(error_msg)
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": error_msg,
                        "sources": None
                    })
