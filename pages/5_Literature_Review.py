"""
Page 5 – Literature Review Generator & Research Gap Finder
Synthesizes findings across papers into a structured literature review.
"""

import streamlit as st

from utils.session_state import init_session_state, get_all_papers, get_vector_store
from utils.llm_client import generate_literature_review, find_research_gaps

st.set_page_config(page_title="Literature Review", page_icon="📖", layout="wide")
init_session_state()

st.title("📖 Literature Review Generator")
st.caption("AI-synthesized literature reviews and research gap analysis across your uploaded papers.")

papers = get_all_papers()
if not papers:
    st.warning("📂 No papers indexed yet. Go to **Upload & Library** first.")
    st.stop()

# ─── Tabs ─────────────────────────────────────────────────────────────────
tab1, tab2 = st.tabs(["📝 Literature Review", "🔭 Research Gap Finder"])

# ════════════════════════════════════════════════════════════════
# TAB 1 — Literature Review
# ════════════════════════════════════════════════════════════════
with tab1:
    st.subheader("Generate a Literature Review")

    topic = st.text_input(
        "Enter your topic / research question",
        placeholder="e.g. 'Transformer models for medical image segmentation'",
    )

    paper_titles = [meta["title"] for meta in papers.values()]
    selected_papers = st.multiselect(
        "Select papers to include",
        options=paper_titles,
        default=paper_titles,
    )
    selected_ids = [pid for pid, meta in papers.items() if meta["title"] in selected_papers]

    top_k = st.slider("Chunks per paper to retrieve", 2, 8, 3)

    if st.button("📝 Generate Literature Review", type="primary", disabled=not topic):
        vs = get_vector_store()
        with st.spinner("Retrieving relevant content from papers..."):
            # Retrieve top chunks from each selected paper
            all_chunks = []
            for pid in selected_ids:
                chunks = vs.search(topic, k=top_k, paper_filter=[pid])
                all_chunks.extend(chunks)

        if not all_chunks:
            st.error("No relevant content found. Try a different topic or add more papers.")
        else:
            with st.spinner("Writing literature review..."):
                review = generate_literature_review(topic, all_chunks)

            st.session_state["lit_review"] = review
            st.session_state["lit_review_topic"] = topic

    if "lit_review" in st.session_state:
        st.markdown(f"### Literature Review: {st.session_state.get('lit_review_topic', '')}")
        st.markdown(st.session_state["lit_review"])

        st.download_button(
            "⬇️ Download Literature Review",
            data=st.session_state["lit_review"],
            file_name="literature_review.md",
            mime="text/markdown",
        )

# ════════════════════════════════════════════════════════════════
# TAB 2 — Research Gap Finder
# ════════════════════════════════════════════════════════════════
with tab2:
    st.subheader("Research Gap & Future Work Finder")
    st.caption(
        "Analyses limitations sections across your papers to identify open problems "
        "and suggest future research directions."
    )

    selected_for_gaps = st.multiselect(
        "Select papers to analyse for gaps",
        options=paper_titles,
        default=paper_titles,
        key="gap_papers",
    )
    selected_ids_gaps = [pid for pid, meta in papers.items() if meta["title"] in selected_for_gaps]

    if st.button("🔭 Find Research Gaps", type="primary", disabled=len(selected_ids_gaps) < 1):
        vs = get_vector_store()

        chunks_by_paper = {}
        for pid in selected_ids_gaps:
            title = papers[pid]["title"]
            chunks = vs.search("limitations future work conclusion", k=4, paper_filter=[pid])
            chunks_by_paper[title] = chunks

        with st.spinner("Analysing gaps across papers..."):
            gap_analysis = find_research_gaps(chunks_by_paper)

        st.session_state["gap_analysis"] = gap_analysis

    if "gap_analysis" in st.session_state:
        st.markdown("### Research Gap Analysis")
        st.markdown(st.session_state["gap_analysis"])

        st.download_button(
            "⬇️ Download Gap Analysis",
            data=st.session_state["gap_analysis"],
            file_name="research_gaps.md",
            mime="text/markdown",
        )
