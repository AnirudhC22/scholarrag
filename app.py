"""
ScholarRAG – Main Entry Point
------------------------------
RAG-powered research paper analysis assistant.

Run with:
    streamlit run app.py
"""

import streamlit as st
from utils.session_state import init_session_state

st.set_page_config(
    page_title="ScholarRAG",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

init_session_state()

# ─── Hero Section ─────────────────────────────────────────────────────────
st.markdown(
    """
    <div style="text-align: center; padding: 2rem 0 1rem;">
        <h1 style="font-size: 3rem;">🎓 ScholarRAG</h1>
        <p style="font-size: 1.2rem; color: #888;">
            Evidence-Grounded Research Paper Analyzer
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.divider()

# ─── Feature Cards ────────────────────────────────────────────────────────
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    ### 📚 Upload & Index
    Upload one or many research PDFs.  
    Auto-chunked and embedded into a FAISS vector store.
    **→ Page: Upload & Library**
    """)

with col2:
    st.markdown("""
    ### 💬 Chat with Citations
    Ask questions, get answers grounded in your papers.  
    Every answer shows its source chunk + page number.
    **→ Page: Chat Q&A**
    """)

with col3:
    st.markdown("""
    ### 📊 Compare & Rank
    Side-by-side comparison table, validity radar charts,  
    and ML-based paper quality scoring.
    **→ Page: Compare Papers**
    """)

col4, col5, col6 = st.columns(3)

with col4:
    st.markdown("""
    ### 🔬 Paper Critique
    AI peer review, statistical validity checks,  
    reproducibility checklist, and metric extraction.
    **→ Page: Paper Critique**
    """)

with col5:
    st.markdown("""
    ### 📖 Literature Review
    Auto-generate structured literature reviews  
    and identify research gaps across papers.
    **→ Page: Literature Review**
    """)

with col6:
    st.markdown("""
    ### 🤖 ML Scoring
    Train a RandomForest model on your labeled papers  
    to predict quality scores with feature importance.
    **→ Page: Compare Papers → ML Scorer**
    """)

st.divider()

# ─── Quick Status ────────────────────────────────────────────────────────
papers = st.session_state.get("papers", {})
vs = st.session_state.get("vector_store")

col_a, col_b, col_c = st.columns(3)
col_a.metric("Papers Indexed", len(papers))
col_b.metric("Total Chunks", vs.total_chunks() if vs else 0)
col_c.metric("Vector Store", "✅ Loaded" if (vs and vs.total_chunks() > 0) else "⚪ Empty")

st.divider()

# ─── Getting Started ─────────────────────────────────────────────────────
with st.expander("🚀 Getting Started", expanded=len(papers) == 0):
    st.markdown("""
    1. **Set up your API key** — copy `.env.example` to `.env` and add your OpenAI or Anthropic key.
    2. **Install dependencies** — `pip install -r requirements.txt`
    3. **Upload papers** — Go to **Upload & Library** and drop your PDFs.
    4. **Ask questions** — Switch to **Chat Q&A** to query your papers.
    5. **Compare** — Use **Compare Papers** to see structured tables and rankings.
    6. **Critique** — Use **Paper Critique** to run validity checks and get AI reviews.
    7. **Synthesize** — Use **Literature Review** to generate reviews or find research gaps.
    """)

st.caption("ScholarRAG · Built with Streamlit, FAISS, SentenceTransformers, and your LLM of choice.")
