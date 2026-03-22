"""
Page 2 – Chat with Citations (RAG Q&A)
Evidence-grounded question answering over uploaded papers.
"""

import streamlit as st
from utils.session_state import (
    init_session_state, get_all_papers, get_vector_store,
    get_chat_history, add_chat_message, clear_chat,
)
from utils.llm_client import rag_answer

st.set_page_config(page_title="Chat Q&A", page_icon="💬", layout="wide")
init_session_state()

st.title("💬 Chat with Your Papers")
st.caption("Ask anything — answers are grounded in your uploaded research papers with citations.")

papers = get_all_papers()
if not papers:
    st.warning("📂 No papers indexed yet. Go to **Upload & Library** to add PDFs first.")
    st.stop()

# ─── Sidebar: Controls ────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ RAG Settings")

    all_titles = {pid: meta["title"] for pid, meta in papers.items()}
    selected_titles = st.multiselect(
        "Filter by paper(s)",
        options=list(all_titles.values()),
        default=list(all_titles.values()),
        help="Leave all selected to search across all papers.",
    )
    selected_ids = [pid for pid, title in all_titles.items() if title in selected_titles]

    top_k = st.slider("Chunks to retrieve (Top-K)", min_value=2, max_value=10, value=5)

    st.divider()
    st.subheader("🧪 Example Questions")
    example_questions = [
        "What is the main contribution of the paper?",
        "What dataset was used and how large is it?",
        "What evaluation metrics were reported?",
        "What are the limitations of this work?",
        "How does this method compare to baselines?",
        "Was statistical significance tested?",
        "What future work is suggested?",
    ]
    for q in example_questions:
        if st.button(q, key=f"eq_{q[:20]}", use_container_width=True):
            st.session_state["prefill_query"] = q

    st.divider()
    if st.button("🗑️ Clear Chat History", use_container_width=True):
        clear_chat()
        st.rerun()

# ─── Chat Display ─────────────────────────────────────────────────────────
chat_container = st.container()
with chat_container:
    history = get_chat_history()
    for msg in history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("chunks"):
                with st.expander(f"📎 {len(msg['chunks'])} Retrieved Chunks", expanded=False):
                    for i, chunk in enumerate(msg["chunks"]):
                        st.markdown(
                            f"**[{i+1}] {chunk['paper_title']}** "
                            f"— p.{chunk['page_num']} | Section: *{chunk['section']}* "
                            f"| Similarity: `{chunk['score']:.3f}`"
                        )
                        st.text(chunk["text"][:400] + ("..." if len(chunk["text"]) > 400 else ""))
                        st.divider()

# ─── Input ────────────────────────────────────────────────────────────────
prefill = st.session_state.pop("prefill_query", "")
user_input = st.chat_input("Ask a question about your papers...", key="chat_input")

# Handle example question prefill
if prefill:
    user_input = prefill

if user_input:
    # Display user message
    with st.chat_message("user"):
        st.markdown(user_input)
    add_chat_message("user", user_input)

    # Retrieve chunks
    vs = get_vector_store()
    paper_filter = selected_ids if selected_ids != list(all_titles.keys()) else None
    chunks = vs.search(user_input, k=top_k, paper_filter=paper_filter)

    if not chunks:
        answer = "⚠️ No relevant content found in the selected papers. Try rephrasing your question or selecting different papers."
        with st.chat_message("assistant"):
            st.markdown(answer)
        add_chat_message("assistant", answer, [])
    else:
        # Generate answer
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                answer = rag_answer(user_input, chunks)
            st.markdown(answer)

            with st.expander(f"📎 {len(chunks)} Retrieved Evidence Chunks", expanded=False):
                for i, chunk in enumerate(chunks):
                    st.markdown(
                        f"**[{i+1}] {chunk['paper_title']}** "
                        f"— p.{chunk['page_num']} | Section: *{chunk['section']}* "
                        f"| Similarity: `{chunk['score']:.3f}`"
                    )
                    st.text(chunk["text"][:400] + ("..." if len(chunk["text"]) > 400 else ""))
                    st.divider()

        add_chat_message("assistant", answer, chunks)
