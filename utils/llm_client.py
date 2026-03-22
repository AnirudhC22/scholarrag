"""
LLM Client
----------
Unified interface for OpenAI, Anthropic, and Ollama (free/local) LLM calls.
Reads provider + model from environment variables.
"""

import os
from typing import List, Dict, Optional
from dotenv import load_dotenv

load_dotenv()

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openai").lower()
LLM_MODEL = os.getenv("LLM_MODEL", "llama3")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "ollama")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")


def call_llm(
    system_prompt: str,
    user_prompt: str,
    max_tokens: int = 1024,
    temperature: float = 0.2,
) -> str:
    """
    Unified LLM call. Returns response text string.
    """
    if LLM_PROVIDER == "anthropic":
        return _call_anthropic(system_prompt, user_prompt, max_tokens, temperature)
    else:
        return _call_openai(system_prompt, user_prompt, max_tokens, temperature)


def _call_openai(system_prompt, user_prompt, max_tokens, temperature) -> str:
    try:
        from openai import OpenAI

        # ── Ollama (free, local) ──────────────────────────────────────────
        client = OpenAI(
            api_key="ollama",
            base_url="http://localhost:11434/v1",
        )
        # ─────────────────────────────────────────────────────────────────

        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=max_tokens,
            temperature=temperature,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return f"[LLM Error - OpenAI/Ollama] {e}"


def _call_anthropic(system_prompt, user_prompt, max_tokens, temperature) -> str:
    try:
        import anthropic
        client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
        message = client.messages.create(
            model=LLM_MODEL,
            max_tokens=max_tokens,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
        )
        return message.content[0].text.strip()
    except Exception as e:
        return f"[LLM Error - Anthropic] {e}"


# ─── Prompt Templates ───────────────────────────────────────────────────────

RAG_SYSTEM = """You are an expert research assistant helping users understand academic papers.
Answer questions ONLY based on the provided context chunks from the papers.
If the answer is not found in the context, say "Not found in the uploaded papers."
Always cite the paper title and page number at the end of relevant sentences using format: [Paper Title, p.X]
Be concise, precise, and academic in tone."""

SUMMARY_SYSTEM = """You are an expert at summarizing academic research papers.
Produce clear, structured summaries covering the key aspects asked.
Use bullet points where appropriate. Be factual and concise."""

EXTRACTION_SYSTEM = """You are an information extraction expert for academic papers.
Extract ONLY what is explicitly stated in the text. If a field is not mentioned, return "Not found".
Return your response as valid JSON only, no extra text."""

CRITIQUE_SYSTEM = """You are a rigorous peer reviewer of academic papers.
Provide balanced, constructive critiques identifying strengths, weaknesses, and missing elements.
Be specific and cite evidence from the paper."""

LITREVIEW_SYSTEM = """You are an expert academic writer specializing in literature reviews.
Synthesize findings across multiple papers into a coherent, well-structured review.
Include inline citations in format [Author et al., Year] or [Paper Title]."""


def rag_answer(query: str, context_chunks: List[Dict]) -> str:
    """Answer query using retrieved chunks as context."""
    context = "\n\n---\n\n".join([
        f"[{c['paper_title']}, p.{c['page_num']} | Section: {c['section']}]\n{c['text']}"
        for c in context_chunks
    ])
    user_prompt = f"""Context from papers:
{context}

Question: {query}

Answer (with citations):"""
    return call_llm(RAG_SYSTEM, user_prompt, max_tokens=1024)


def summarize_paper(full_text: str, paper_title: str, summary_type: str = "full") -> str:
    """Generate paper summary. summary_type: full | abstract | methods | results | limitations"""
    prompts = {
        "full": "Provide a comprehensive summary with: (1) Problem & Motivation (2) Key Contributions (3) Methodology (4) Main Results (5) Limitations",
        "abstract": "Summarize the abstract and core problem statement in 3-5 sentences.",
        "methods": "Summarize the methodology section: datasets used, model architecture, training procedure.",
        "results": "Summarize all reported results, metrics, and performance numbers.",
        "limitations": "List all stated or implied limitations and weaknesses of this work.",
        "contributions": "List the novel contributions and 'what's new' aspects of this paper.",
    }
    instruction = prompts.get(summary_type, prompts["full"])
    truncated = " ".join(full_text.split()[:3000])
    user_prompt = f"""Paper: {paper_title}

Text:
{truncated}

Task: {instruction}"""
    return call_llm(SUMMARY_SYSTEM, user_prompt, max_tokens=800)


def extract_structured_info(full_text: str, paper_title: str) -> Dict:
    """Extract structured metadata from paper as JSON dict."""
    truncated = " ".join(full_text.split()[:3000])
    user_prompt = f"""Paper: {paper_title}

Text:
{truncated}

Extract the following fields and return as JSON:
{{
  "research_objective": "...",
  "dataset_name": "...",
  "dataset_size": "...",
  "model_used": "...",
  "baseline_models": ["...", "..."],
  "metrics_reported": ["...", "..."],
  "best_result": "...",
  "p_values_reported": true/false,
  "confidence_intervals_reported": true/false,
  "sample_size_mentioned": "...",
  "conclusion": "...",
  "limitations": "...",
  "future_work": "..."
}}"""
    raw = call_llm(EXTRACTION_SYSTEM, user_prompt, max_tokens=800, temperature=0.0)
    import json, re
    try:
        clean = re.sub(r"```(?:json)?", "", raw).strip().rstrip("```").strip()
        return json.loads(clean)
    except Exception:
        return {"raw_extraction": raw, "parse_error": True}


def critique_paper(full_text: str, paper_title: str) -> Dict:
    """Generate structured critique with strengths/weaknesses/stats issues."""
    truncated = " ".join(full_text.split()[:3000])
    user_prompt = f"""Paper: {paper_title}

Text:
{truncated}

Provide a structured critique as JSON:
{{
  "strengths": ["...", "..."],
  "weaknesses": ["...", "..."],
  "statistical_concerns": ["...", "..."],
  "reproducibility_issues": ["...", "..."],
  "missing_elements": ["...", "..."],
  "overall_assessment": "...",
  "recommended_score": 1-10
}}"""
    raw = call_llm(CRITIQUE_SYSTEM, user_prompt, max_tokens=900, temperature=0.1)
    import json, re
    try:
        clean = re.sub(r"```(?:json)?", "", raw).strip().rstrip("```").strip()
        return json.loads(clean)
    except Exception:
        return {"raw_critique": raw, "parse_error": True}


def generate_literature_review(topic: str, context_chunks: List[Dict]) -> str:
    """Generate a literature review on topic using chunks from multiple papers."""
    context = "\n\n---\n\n".join([
        f"[{c['paper_title']}, p.{c['page_num']}]\n{c['text']}"
        for c in context_chunks[:15]
    ])
    user_prompt = f"""Topic: {topic}

Excerpts from papers:
{context}

Write a structured literature review (500-800 words) covering:
1. Overview of the field
2. Key approaches and methods
3. Benchmark results comparison
4. Common limitations
5. Open problems and future directions

Include inline citations to the papers."""
    return call_llm(LITREVIEW_SYSTEM, user_prompt, max_tokens=1200)


def find_research_gaps(chunks_by_paper: Dict[str, List[Dict]]) -> str:
    """Identify research gaps across multiple papers."""
    combined_limitations = []
    for paper_title, chunks in chunks_by_paper.items():
        lim_chunks = [c for c in chunks if "limitation" in c.get("section", "").lower()]
        if not lim_chunks:
            lim_chunks = chunks[:3]
        for c in lim_chunks[:2]:
            combined_limitations.append(f"[{paper_title}]: {c['text'][:300]}")

    context = "\n\n".join(combined_limitations)
    user_prompt = f"""Limitations and conclusions from multiple papers:

{context}

Based on these papers:
1. What are the most common limitations across papers?
2. What problems remain unsolved?
3. What are promising future research directions?
4. What gaps exist in the current literature?

Format as a structured research gap analysis."""
    return call_llm(
        "You are a research strategist identifying gaps in the academic literature. Be specific and insightful.",
        user_prompt,
        max_tokens=900,
    )