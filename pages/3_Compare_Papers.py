"""
Page 3 – Compare Papers
Structured comparison table, performance charts, and paper ranking.
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import json

from utils.session_state import init_session_state, get_all_papers, get_paper_scorer
from utils.llm_client import extract_structured_info
from models.paper_scorer import extract_features, compute_novelty_scores, PaperScorer

st.set_page_config(page_title="Compare Papers", page_icon="📊", layout="wide")
init_session_state()

st.title("📊 Compare Papers")
st.caption("Side-by-side structured comparison, metric charts, and AI-powered paper ranking.")

papers = get_all_papers()
if len(papers) < 1:
    st.warning("📂 Upload at least one paper in **Upload & Library** first.")
    st.stop()

# ─── Extract Info ────────────────────────────────────────────────────────
st.subheader("🔍 Extract Structured Information")

paper_ids = list(papers.keys())
paper_titles = [papers[pid]["title"] for pid in paper_ids]

selected_for_extraction = st.multiselect(
    "Select papers to extract info from",
    options=paper_titles,
    default=paper_titles,
)
selected_ids_for_ext = [pid for pid in paper_ids if papers[pid]["title"] in selected_for_extraction]

if st.button("⚡ Extract / Refresh Info from Selected Papers", type="primary"):
    for pid in selected_ids_for_ext:
        meta = papers[pid]
        if not meta.get("extraction") or st.session_state.get(f"reextract_{pid}"):
            with st.spinner(f"Extracting from '{meta['title']}'..."):
                info = extract_structured_info(meta["full_text"], meta["title"])
                papers[pid]["extraction"] = info
    st.success("✅ Extraction complete!")
    st.rerun()

# ─── Comparison Table ────────────────────────────────────────────────────
st.divider()
st.subheader("📋 Structured Comparison Table")

rows = []
for pid in selected_ids_for_ext:
    meta = papers[pid]
    ext = meta.get("extraction", {})
    stats = meta.get("stats", {})

    if ext.get("parse_error"):
        raw = ext.get("raw_extraction", "")
        # Attempt to display partial info
        ext = {}

    rows.append({
        "Paper": meta["title"],
        "Research Objective": ext.get("research_objective", "—")[:80],
        "Dataset": ext.get("dataset_name", "—"),
        "Dataset Size": ext.get("dataset_size", "—"),
        "Model Used": ext.get("model_used", "—")[:60],
        "Baselines": ", ".join(ext.get("baseline_models", [])[:3]) or "—",
        "Metrics": ", ".join(ext.get("metrics_reported", [])[:4]) or "—",
        "Best Result": ext.get("best_result", "—")[:80],
        "P-value ✓": "✅" if stats.get("has_pvalue") else "❌",
        "CI/Std ✓": "✅" if stats.get("has_ci") else "❌",
        "Baselines ✓": "✅" if stats.get("has_baseline") else "❌",
        "Validity Score": stats.get("validity_score", 0),
        "Pages": meta.get("num_pages", "?"),
    })

if rows:
    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True, hide_index=True)

    # Download comparison table
    csv = df.to_csv(index=False)
    st.download_button(
        "⬇️ Download Table as CSV",
        data=csv,
        file_name="paper_comparison.csv",
        mime="text/csv",
    )
else:
    st.info("Click **Extract Info** above to populate the table.")

# ─── Validity Score Chart ─────────────────────────────────────────────────
st.divider()
st.subheader("📈 Statistical Validity Scores")

if rows:
    df_chart = pd.DataFrame([
        {"Paper": r["Paper"][:40], "Validity Score": r["Validity Score"]}
        for r in rows
    ])
    fig = px.bar(
        df_chart,
        x="Paper",
        y="Validity Score",
        color="Validity Score",
        color_continuous_scale="RdYlGn",
        range_color=[0, 100],
        title="Statistical Validity Score by Paper",
        text="Validity Score",
    )
    fig.update_traces(texttemplate="%{text}", textposition="outside")
    fig.update_layout(showlegend=False, yaxis_range=[0, 110])
    st.plotly_chart(fig, use_container_width=True)

# ─── Metric Radar Chart ───────────────────────────────────────────────────
st.divider()
st.subheader("🕸️ Feature Radar Chart")

if len(papers) >= 2:
    radar_papers = st.multiselect(
        "Select papers for radar comparison",
        options=paper_titles,
        default=paper_titles[:min(4, len(paper_titles))],
        key="radar_select",
    )

    radar_data = []
    categories = ["P-values", "CI/Std Dev", "Baselines", "Ablation", "Reproducibility", "Metrics (norm)"]

    for title in radar_papers:
        pid = next((p for p in paper_ids if papers[p]["title"] == title), None)
        if not pid:
            continue
        stats = papers[pid].get("stats", {})
        values = [
            int(stats.get("has_pvalue", False)),
            int(stats.get("has_ci", False)),
            int(stats.get("has_baseline", False)),
            int(stats.get("has_ablation", False)),
            int(stats.get("has_reproducibility", False)),
            min(len(stats.get("metrics_used", [])) / 5, 1.0),
        ]
        radar_data.append({"title": title[:30], "values": values})

    if radar_data:
        fig = go.Figure()
        for rd in radar_data:
            fig.add_trace(go.Scatterpolar(
                r=rd["values"] + [rd["values"][0]],
                theta=categories + [categories[0]],
                fill="toself",
                name=rd["title"],
                opacity=0.7,
            ))
        fig.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
            showlegend=True,
            title="Statistical Rigor Comparison",
        )
        st.plotly_chart(fig, use_container_width=True)

# ─── Paper Ranking ────────────────────────────────────────────────────────
st.divider()
st.subheader("🏆 Paper Ranking (ML Scorer)")

scorer = get_paper_scorer()

# Compute novelty scores
texts = {pid: papers[pid]["full_text"] for pid in paper_ids}
if len(papers) >= 2 and not any(papers[pid].get("novelty_score") for pid in paper_ids):
    with st.spinner("Computing novelty scores..."):
        novelty_scores = compute_novelty_scores(texts)
    for pid in paper_ids:
        papers[pid]["novelty_score"] = novelty_scores.get(pid, 0.5)

features_map = {}
for pid in selected_ids_for_ext:
    meta = papers[pid]
    stats = meta.get("stats", {})
    novelty = meta.get("novelty_score", 0.5)
    feats = extract_features(meta, stats, novelty)
    features_map[meta["title"]] = feats

if features_map:
    rankings = scorer.rank_papers(features_map)

    col1, col2, col3 = st.columns([4, 2, 2])
    col1.markdown("**Paper**")
    col2.markdown("**Score**")
    col3.markdown("**Quality Label**")

    label_colors = {"Strong": "🟢", "Average": "🟡", "Weak": "🔴"}
    for rank, (title, score, label) in enumerate(rankings, 1):
        c1, c2, c3 = st.columns([4, 2, 2])
        c1.markdown(f"**#{rank}** {title[:50]}")
        c2.progress(int(score) / 100, text=f"{score:.1f}/100")
        c3.markdown(f"{label_colors.get(label, '⚪')} {label}")

# ─── Manual Label Training ────────────────────────────────────────────────
with st.expander("🤖 Train ML Scorer (Label Your Papers)", expanded=False):
    st.info(
        "Label each paper to train the RandomForest scorer. "
        "Need at least 5 labeled papers. Labels: 0=Weak, 1=Average, 2=Strong."
    )
    label_map = {"Weak (0)": 0, "Average (1)": 1, "Strong (2)": 2}
    training_data = []

    for pid in paper_ids:
        meta = papers[pid]
        stats = meta.get("stats", {})
        novelty = meta.get("novelty_score", 0.5)
        feats = extract_features(meta, stats, novelty)

        selected_label = st.selectbox(
            f"Label for '{meta['title'][:40]}'",
            options=list(label_map.keys()),
            key=f"label_{pid}",
        )
        training_data.append({"features": feats, "label": label_map[selected_label]})

    if st.button("🏋️ Train Model on These Labels", type="primary"):
        result = scorer.train(training_data)
        if "error" in result:
            st.error(result["error"])
        else:
            st.success(f"✅ Model trained! Accuracy: {result['accuracy']:.2%}")
            st.json(result.get("feature_importance", {}))
