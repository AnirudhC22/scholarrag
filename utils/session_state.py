"""
Session State Manager
---------------------
Centralises all Streamlit session_state keys for ScholarRAG.
Call `init_session_state()` at the top of app.py.
"""

import streamlit as st
import os
from pathlib import Path


VECTOR_STORE_PATH = os.getenv("VECTOR_STORE_PATH", "./data/vectorstore")
DATA_DIR = "./data"


def init_session_state():
    """Initialize all session state keys if not already set."""

    # ── Paper library ──────────────────────────────────────────────────────
    if "papers" not in st.session_state:
        # {paper_id: {title, file_path, num_pages, num_chunks, full_text, sections_found, stats, extraction, features}}
        st.session_state.papers = {}

    # ── Vector store ──────────────────────────────────────────────────────
    if "vector_store" not in st.session_state:
        from utils.vector_store import VectorStore
        vs = VectorStore()
        vs.load(VECTOR_STORE_PATH)
        st.session_state.vector_store = vs

    # ── Chat history ──────────────────────────────────────────────────────
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []  # List of {role, content, chunks}

    # ── Paper scorer ──────────────────────────────────────────────────────
    if "paper_scorer" not in st.session_state:
        from models.paper_scorer import PaperScorer
        st.session_state.paper_scorer = PaperScorer()

    # ── UI state ──────────────────────────────────────────────────────────
    if "active_paper_filter" not in st.session_state:
        st.session_state.active_paper_filter = []  # list of paper_ids to filter RAG

    # ── Training data for ML model ────────────────────────────────────────
    if "training_labels" not in st.session_state:
        st.session_state.training_labels = {}  # {paper_id: 0|1|2}


def save_vector_store():
    """Persist vector store to disk."""
    Path(DATA_DIR).mkdir(parents=True, exist_ok=True)
    st.session_state.vector_store.save(VECTOR_STORE_PATH)


def add_paper(paper_id: str, metadata: dict):
    """Register a paper in session state."""
    st.session_state.papers[paper_id] = metadata


def remove_paper(paper_id: str):
    """Remove paper from session state and vector store."""
    if paper_id in st.session_state.papers:
        del st.session_state.papers[paper_id]
    st.session_state.vector_store.remove_paper(paper_id)
    save_vector_store()


def get_all_papers():
    return st.session_state.papers


def get_vector_store():
    return st.session_state.vector_store


def get_paper_scorer():
    return st.session_state.paper_scorer


def get_chat_history():
    return st.session_state.chat_history


def add_chat_message(role: str, content: str, chunks=None):
    st.session_state.chat_history.append({
        "role": role,
        "content": content,
        "chunks": chunks or [],
    })


def clear_chat():
    st.session_state.chat_history = []
