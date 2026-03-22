"""
Page 1 – Upload & Library
Upload PDFs, index them into the vector store, manage the paper library.
"""

import streamlit as st
import os
import tempfile
import time
from pathlib import Path

from utils.session_state import (
    init_session_state, add_paper, remove_paper,
    get_all_papers, get_vector_store, save_vector_store,
)
from utils.pdf_processor import process_pdf
from utils.stats_checker import check_statistical_validity, reproducibility_checklist
from models.paper_scorer import extract_features, compute_novelty_scores, PaperScorer

st.set_page_config(page_title="Upload & Library", page_icon="📚", layout="wide")
init_session_state()

st.title("📚 Paper Library")
st.caption("Upload academic PDFs to index them for Q&A, comparison, and critique.")

# ─── Upload Section ─────────────────────────────────────────────────────────
st.subheader("Upload Papers")
uploaded_files = st.file_uploader(
    "Drop one or more PDF files",
    type=["pdf"],
    accept_multiple_files=True,
    help="Supports single papers or a batch of up to 20 PDFs.",
)

if uploaded_files:
    if st.button("🚀 Index All Uploaded Papers", type="primary"):
        vs = get_vector_store()
        papers = get_all_papers()
        progress = st.progress(0, text="Starting...")

        for i, uploaded_file in enumerate(uploaded_files):
            file_name = uploaded_file.name
            progress.progress((i) / len(uploaded_files), text=f"Processing: {file_name}")

            # Save to temp file
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded_file.read())
                tmp_path = tmp.name

            try:
                paper_title = Path(file_name).stem.replace("_", " ").replace("-", " ")
                chunks, metadata = process_pdf(tmp_path, paper_title=paper_title)

                paper_id = metadata["paper_id"]

                # Skip if already indexed
                if paper_id in papers:
                    st.info(f"⏭️ '{paper_title}' already indexed — skipping.")
                    continue

                # Add to vector store
                count = vs.add_chunks(chunks)

                # Run stats check
                stats = check_statistical_validity(metadata["full_text"])
                repro = reproducibility_checklist(metadata["full_text"])
                metadata["stats"] = stats
                metadata["reproducibility"] = repro
                metadata["extraction"] = {}
                metadata["features"] = {}

                add_paper(paper_id, metadata)
                st.success(f"✅ '{paper_title}' — {count} chunks indexed ({metadata['num_pages']} pages)")

            except Exception as e:
                st.error(f"❌ Failed to process '{file_name}': {e}")
            finally:
                os.unlink(tmp_path)

            progress.progress((i + 1) / len(uploaded_files), text=f"Done: {file_name}")

        # Save vector store
        save_vector_store()

        # Compute novelty scores across all papers
        all_papers = get_all_papers()
        if len(all_papers) >= 2:
            texts = {pid: m["full_text"] for pid, m in all_papers.items()}
            with st.spinner("Computing novelty scores..."):
                novelty = compute_novelty_scores(texts)
            scorer = PaperScorer()
            for pid, meta in all_papers.items():
                feats = extract_features(meta, meta.get("stats", {}), novelty.get(pid, 0.5))
                meta["features"] = feats
                meta["novelty_score"] = novelty.get(pid, 0.5)

        progress.progress(1.0, text="✅ All papers indexed!")
        time.sleep(0.5)
        progress.empty()
        st.balloons()

# ─── Library View ─────────────────────────────────────────────────────────
st.divider()
st.subheader("📖 Indexed Papers")

papers = get_all_papers()
if not papers:
    st.info("No papers indexed yet. Upload PDFs above to get started.")
else:
    st.caption(f"{len(papers)} paper(s) in library · {get_vector_store().total_chunks()} total chunks")

    for paper_id, meta in papers.items():
        with st.expander(f"📄 {meta['title']}", expanded=False):
            col1, col2, col3 = st.columns([2, 2, 1])
            with col1:
                st.metric("Pages", meta.get("num_pages", "?"))
            with col2:
                st.metric("Chunks", meta.get("num_chunks", "?"))
            with col3:
                validity_score = meta.get("stats", {}).get("validity_score", 0)
                st.metric("Validity Score", f"{validity_score}/100")

            stats = meta.get("stats", {})
            if stats:
                cols = st.columns(4)
                cols[0].markdown(
                    "🟢 P-values" if stats.get("has_pvalue") else "🔴 No P-values"
                )
                cols[1].markdown(
                    "🟢 CI/Std Dev" if stats.get("has_ci") else "🔴 No CI"
                )
                cols[2].markdown(
                    "🟢 Baselines" if stats.get("has_baseline") else "🔴 No Baselines"
                )
                cols[3].markdown(
                    "🟢 Reproducible" if stats.get("has_reproducibility") else "🔴 Not Reproducible"
                )

            sections = meta.get("sections_found", [])
            if sections:
                st.caption(f"Sections: {', '.join(sections[:8])}")

            if st.button(f"🗑️ Remove '{meta['title']}'", key=f"rm_{paper_id}"):
                remove_paper(paper_id)
                st.rerun()
