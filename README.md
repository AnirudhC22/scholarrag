# 🎓 ScholarRAG — Evidence-Grounded Research Paper Analyzer

A full-stack RAG (Retrieval-Augmented Generation) application that lets you upload academic PDFs and:
- Ask questions grounded in the papers (with citations)
- Generate section-wise summaries
- Extract structured metadata (dataset, model, metrics, baselines)
- Run statistical validity and reproducibility checks
- Compare papers side-by-side with charts
- Score and rank papers with an ML model (RandomForest)
- Generate literature reviews and find research gaps

---

## 📁 Project Structure

```
scholarrag/
├── app.py                         # Main Streamlit entry point (home page)
├── requirements.txt               # All Python dependencies
├── .env.example                   # Environment variable template
├── .streamlit/
│   └── config.toml                # Streamlit theme + server settings
│
├── pages/                         # Streamlit multi-page app
│   ├── 1_Upload_Library.py        # Upload PDFs, manage paper library
│   ├── 2_Chat_QA.py               # RAG Q&A with citations
│   ├── 3_Compare_Papers.py        # Comparison table, charts, ML ranking
│   ├── 4_Paper_Critique.py        # AI critique, stats check, reproducibility
│   └── 5_Literature_Review.py     # Literature review + gap finder
│
├── utils/
│   ├── pdf_processor.py           # PDF extraction + chunking (PyMuPDF)
│   ├── vector_store.py            # FAISS + SentenceTransformer embeddings
│   ├── llm_client.py              # OpenAI / Anthropic LLM abstraction
│   ├── stats_checker.py           # Statistical validity heuristics
│   └── session_state.py           # Streamlit session state manager
│
├── models/
│   └── paper_scorer.py            # ML-based paper quality scorer (RandomForest)
│
└── data/                          # Auto-created at runtime
    ├── vectorstore/               # Persisted FAISS index
    └── paper_scorer.pkl           # Trained ML model (if trained)
```

---

## ⚙️ Prerequisites

- Python **3.9 or higher**
- pip
- An API key from **OpenAI** (GPT-3.5/GPT-4) **OR** **Anthropic** (Claude)

---

## 🚀 Setup & Run Instructions

### Step 1 — Clone / Download the Project

```bash
# If using git:
git clone <your-repo-url>
cd scholarrag

# Or just unzip the downloaded folder and cd into it
cd scholarrag
```

---

### Step 2 — Create a Virtual Environment (Recommended)

```bash
# Create virtual environment
python -m venv venv

# Activate it:
# On macOS/Linux:
source venv/bin/activate

# On Windows (PowerShell):
venv\Scripts\Activate.ps1

# On Windows (Command Prompt):
venv\Scripts\activate.bat
```

---

### Step 3 — Install Dependencies

```bash
pip install -r requirements.txt
```

> ⏱️ First install takes ~5 minutes due to PyTorch and sentence-transformers.  
> The embedding model (~80MB) downloads automatically on first run.

**If you hit issues with PyTorch (especially on Windows/Mac):**
```bash
# CPU-only PyTorch (lighter, no GPU needed):
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

---

### Step 4 — Configure Your API Key

```bash
# Copy the example env file
cp .env.example .env
```

Open `.env` in any text editor and fill in your key:

```env
# For OpenAI:
OPENAI_API_KEY=sk-your-openai-key-here
LLM_PROVIDER=openai
LLM_MODEL=gpt-3.5-turbo

# --- OR for Anthropic Claude ---
ANTHROPIC_API_KEY=sk-ant-your-anthropic-key-here
LLM_PROVIDER=anthropic
LLM_MODEL=claude-3-haiku-20240307
```

> 💡 **Only ONE provider is required.** GPT-3.5-turbo is cheapest for testing.

---

### Step 5 — Run the App

```bash
streamlit run app.py
```

The app will open automatically at **http://localhost:8501**

---

## 📖 How to Use

### 1. Upload Papers (Page: Upload & Library)
- Click **Upload & Library** in the sidebar
- Drag & drop 1–20 PDF files
- Click **Index All Uploaded Papers**
- Wait for indexing to complete (chunking + embedding)

### 2. Ask Questions (Page: Chat Q&A)
- Go to **Chat Q&A**
- Type any question about your papers
- The system retrieves relevant chunks and generates a cited answer
- Use the sidebar to filter by specific papers or adjust Top-K

**Example questions:**
- "What dataset was used and how large is it?"
- "What is the main contribution?"
- "How did they evaluate performance?"
- "What are the limitations of this approach?"
- "Compare the methodologies of the papers."

### 3. Extract & Compare (Page: Compare Papers)
- Click **Extract / Refresh Info** to auto-extract: dataset, model, baselines, metrics
- View the structured comparison table
- See validity score bar charts and radar charts
- View paper rankings from the ML scorer
- Label papers manually to train the RandomForest model

### 4. Deep Analysis (Page: Paper Critique)
- Select any indexed paper
- **Summaries tab**: Generate full, methods, results, or limitations summary
- **AI Critique tab**: Get structured strengths/weaknesses/concerns
- **Stats Check tab**: See the statistical validity gauge and warnings
- **Reproducibility tab**: Check items against NeurIPS-style checklist
- **Extracted Results tab**: See all numeric metric values found

### 5. Literature Review (Page: Literature Review)
- Enter a research topic/question
- Click **Generate Literature Review** for a multi-paper synthesis
- Use **Research Gap Finder** to identify open problems across papers

---

## 🔑 Environment Variables Reference

| Variable | Default | Description |
|---|---|---|
| `LLM_PROVIDER` | `openai` | `openai` or `anthropic` |
| `LLM_MODEL` | `gpt-3.5-turbo` | Model name for chosen provider |
| `OPENAI_API_KEY` | — | Your OpenAI secret key |
| `ANTHROPIC_API_KEY` | — | Your Anthropic secret key |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | SentenceTransformer model (free, local) |
| `VECTOR_STORE_PATH` | `./data/vectorstore` | Where FAISS index is saved |
| `TOP_K` | `5` | Default chunks to retrieve per query |

---

## 🧠 Technical Architecture

```
PDF Upload
    │
    ▼
pdf_processor.py
  ├── PyMuPDF text extraction (page-by-page)
  ├── Section detection (regex + keywords)
  └── Sliding-window chunking (500 words, 100 overlap)
    │
    ▼
vector_store.py
  ├── SentenceTransformer embeddings (all-MiniLM-L6-v2)
  ├── FAISS IndexFlatIP (cosine similarity via L2-normalized vectors)
  └── Persist to disk (index.faiss + chunks.pkl)
    │
    ▼
RAG Query Pipeline
  ├── Query → embed → FAISS top-k search
  ├── Optional paper_id filter
  └── LLM prompt: system + retrieved chunks + query → cited answer
    │
    ▼
Analytics Pipeline
  ├── stats_checker.py  → heuristic flags (p-values, CI, baselines)
  ├── llm_client.py     → structured info extraction (JSON)
  └── paper_scorer.py   → RandomForest scoring (10 features)
```

---

## 📊 ML Component Details

**Paper Scorer (RandomForest)**

Features used:
- `num_pages` — paper length
- `num_chunks` — proxy for content density
- `has_pvalue` — statistical significance present
- `has_ci` — confidence intervals present
- `has_baseline` — comparison to baselines
- `has_ablation` — ablation study present
- `has_reproducibility` — code/detail availability
- `num_metrics` — number of evaluation metrics
- `flesch_score` — reading ease (textstat)
- `novelty_score` — embedding distance from other papers

**Labels (manual):** 0=Weak, 1=Average, 2=Strong  
Train via the **Compare Papers → Train ML Scorer** section.

---

## ⚠️ Troubleshooting

**`ModuleNotFoundError: No module named 'fitz'`**
```bash
pip install PyMuPDF
```

**`Error: OPENAI_API_KEY not set`**
- Make sure `.env` exists (not just `.env.example`) and contains your key.

**`FAISS not found`**
```bash
pip install faiss-cpu
```

**Streamlit shows blank page**
- Try: `streamlit run app.py --server.port 8502`

**Slow embedding on first run**
- Normal! The `all-MiniLM-L6-v2` model (~80MB) downloads once and caches.

**Out of memory with large PDFs**
- Reduce chunk_size in `utils/pdf_processor.py` (default: 500 words)
- Upload fewer papers at once

---

## 💰 Estimated API Costs

| Task | Model | Approx Cost |
|---|---|---|
| Q&A (per question) | GPT-3.5-turbo | ~$0.002 |
| Paper summary | GPT-3.5-turbo | ~$0.005 |
| Extraction (per paper) | GPT-3.5-turbo | ~$0.005 |
| Critique (per paper) | GPT-3.5-turbo | ~$0.008 |
| Literature Review | GPT-3.5-turbo | ~$0.015 |

> For a full project demo with 10 papers: **~$0.50–$1.00 total**  
> Switch to GPT-4 for better quality at ~10x the cost.

---

## 📝 Deliverable Checklist

- [x] Streamlit multi-page app
- [x] PDF ingestion pipeline (PyMuPDF + pdfplumber fallback)
- [x] FAISS vector store with SentenceTransformer embeddings
- [x] RAG Q&A with citations (paper, page, section)
- [x] Auto summaries (full, abstract, methods, results, limitations)
- [x] Structured information extraction (JSON)
- [x] Statistical validity checker (8+ heuristic checks)
- [x] Reproducibility checklist
- [x] Paper comparison table + Plotly charts
- [x] ML paper scorer (RandomForest, 10 features)
- [x] Paper ranking with quality labels
- [x] Literature review generator
- [x] Research gap finder
- [x] OpenAI + Anthropic support
- [x] Persistent vector store

---

*ScholarRAG — Built with Streamlit · FAISS · SentenceTransformers · scikit-learn*
