"""
Page 4 – Paper Critique & Analysis
Individual paper deep-dive: summaries, critique, stats check, reproducibility checklist.
"""

import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from utils.session_state import init_session_state, get_all_papers
from utils.llm_client import summarize_paper, critique_paper
from utils.stats_checker import (
    check_statistical_validity, get_validity_label,
    extract_numeric_results, reproducibility_checklist,
)

st.set_page_config(page_title="Paper Critique", page_icon="🔬", layout="wide")
init_session_state()

st.title("🔬 Paper Critique & Deep Analysis")
st.caption("AI-powered critique, statistical validity checks, and reproducibility assessment.")

papers = get_all_papers()
if not papers:
    st.warning("📂 No papers indexed yet. Go to **Upload & Library** first.")
    st.stop()

# ─── Paper Selector ────────────────────────────────────────────────────────
paper_titles = {pid: meta["title"] for pid, meta in papers.items()}
selected_title = st.selectbox("Select a paper to analyse", list(paper_titles.values()))
selected_pid = next(pid for pid, t in paper_titles.items() if t == selected_title)
meta = papers[selected_pid]
full_text = meta["full_text"]

st.markdown(f"## 📄 {meta['title']}")
st.caption(f"{meta['num_pages']} pages · {meta['num_chunks']} chunks · Sections: {', '.join(meta.get('sections_found', [])[:6])}")

# ─── Tabs ─────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📝 Summaries",
    "🔍 AI Critique",
    "📊 Stats Check",
    "✅ Reproducibility",
    "🔢 Extracted Results",
])

# ════════════════════════════════════════════════════════════════
# TAB 1 — Summaries
# ════════════════════════════════════════════════════════════════
with tab1:
    st.subheader("Paper Summaries")

    summary_types = {
        "Full Summary": "full",
        "Abstract & Problem": "abstract",
        "Methodology": "methods",
        "Results & Metrics": "results",
        "Limitations": "limitations",
        "Key Contributions": "contributions",
    }

    selected_summary = st.selectbox("Summary Type", list(summary_types.keys()))
    summary_key = f"summary_{selected_pid}_{summary_types[selected_summary]}"

    if st.button("🤖 Generate Summary", type="primary", key="gen_summary"):
        with st.spinner("Generating summary..."):
            summary = summarize_paper(
                full_text,
                meta["title"],
                summary_type=summary_types[selected_summary],
            )
        st.session_state[summary_key] = summary

    if summary_key in st.session_state:
        st.markdown(st.session_state[summary_key])
        st.download_button(
            "⬇️ Download Summary",
            data=st.session_state[summary_key],
            file_name=f"{meta['title'][:30]}_summary.txt",
        )
    else:
        st.info("Click **Generate Summary** to produce an AI-powered summary of this section.")

# ════════════════════════════════════════════════════════════════
# TAB 2 — AI Critique
# ════════════════════════════════════════════════════════════════
with tab2:
    st.subheader("AI Peer Review")
    critique_key = f"critique_{selected_pid}"

    if st.button("🔍 Generate Critique", type="primary", key="gen_critique"):
        with st.spinner("Running AI critique..."):
            critique = critique_paper(full_text, meta["title"])
        st.session_state[critique_key] = critique

    if critique_key in st.session_state:
        c = st.session_state[critique_key]

        if c.get("parse_error"):
            st.markdown(c.get("raw_critique", ""))
        else:
            score = c.get("recommended_score", 5)
            st.metric("Overall Score", f"{score}/10")

            col1, col2 = st.columns(2)
            with col1:
                st.markdown("### ✅ Strengths")
                for s in c.get("strengths", []):
                    st.markdown(f"- {s}")

            with col2:
                st.markdown("### ❌ Weaknesses")
                for w in c.get("weaknesses", []):
                    st.markdown(f"- {w}")

            if c.get("statistical_concerns"):
                st.markdown("### ⚠️ Statistical Concerns")
                for sc in c.get("statistical_concerns", []):
                    st.warning(sc)

            if c.get("reproducibility_issues"):
                st.markdown("### 🔄 Reproducibility Issues")
                for ri in c.get("reproducibility_issues", []):
                    st.warning(ri)

            if c.get("missing_elements"):
                st.markdown("### 🔎 Missing Elements")
                for me in c.get("missing_elements", []):
                    st.info(me)

            st.markdown("### 💬 Overall Assessment")
            st.markdown(c.get("overall_assessment", "—"))
    else:
        st.info("Click **Generate Critique** for a structured AI peer review.")

# ════════════════════════════════════════════════════════════════
# TAB 3 — Statistical Validity
# ════════════════════════════════════════════════════════════════
with tab3:
    st.subheader("Statistical Validity Check")

    stats = meta.get("stats") or check_statistical_validity(full_text)
    papers[selected_pid]["stats"] = stats

    validity_score = stats["validity_score"]
    label, color = get_validity_label(validity_score)

    col1, col2, col3 = st.columns(3)
    col1.metric("Validity Score", f"{validity_score}/100")
    col2.metric("Quality Label", label)
    col3.metric("Metrics Found", len(stats.get("metrics_used", [])))

    # Gauge chart
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=validity_score,
        domain={"x": [0, 1], "y": [0, 1]},
        title={"text": "Statistical Validity"},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": "darkblue"},
            "steps": [
                {"range": [0, 40], "color": "#ff4444"},
                {"range": [40, 70], "color": "#ffaa00"},
                {"range": [70, 100], "color": "#44bb44"},
            ],
        },
    ))
    fig.update_layout(height=300)
    st.plotly_chart(fig, use_container_width=True)

    if stats.get("warnings"):
        st.markdown("### ⚠️ Warnings")
        for w in stats["warnings"]:
            st.warning(w)

    if stats.get("positives"):
        st.markdown("### ✅ Passed Checks")
        for p in stats["positives"]:
            st.success(p)

    if stats.get("sample_sizes_found"):
        st.markdown(f"**Sample sizes found:** {stats['sample_sizes_found']}")

    if stats.get("metrics_used"):
        st.markdown(f"**Evaluation metrics:** {', '.join(stats['metrics_used'])}")

# ════════════════════════════════════════════════════════════════
# TAB 4 — Reproducibility Checklist
# ════════════════════════════════════════════════════════════════
with tab4:
    st.subheader("Reproducibility Checklist")
    st.caption("Based on NeurIPS/ICML reproducibility checklists.")

    repro = meta.get("reproducibility") or reproducibility_checklist(full_text)
    papers[selected_pid]["reproducibility"] = repro

    passed = sum(1 for v in repro.values() if v)
    total = len(repro)
    st.metric("Reproducibility Score", f"{passed}/{total}")
    st.progress(passed / total)

    for item, status in repro.items():
        icon = "✅" if status else "❌"
        st.markdown(f"{icon} **{item}**")

# ════════════════════════════════════════════════════════════════
# TAB 5 — Extracted Numeric Results
# ════════════════════════════════════════════════════════════════
with tab5:
    st.subheader("Extracted Numeric Results")
    st.caption("Automatically extracted metric values from the paper text.")

    results = extract_numeric_results(full_text)

    if results:
        import pandas as pd
        df = pd.DataFrame(results)
        df = df.sort_values("value", ascending=False).drop_duplicates(subset=["metric", "value"])
        st.dataframe(df[["metric", "value", "unit", "context"]], use_container_width=True, hide_index=True)

        # Bar chart
        if len(df) > 1:
            fig = px.bar(
                df.head(10),
                x="context",
                y="value",
                color="metric",
                title="Reported Metric Values",
                labels={"context": "Context", "value": "Value"},
            )
            fig.update_layout(xaxis_tickangle=-45)
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No standard numeric metric results detected in the text.")
