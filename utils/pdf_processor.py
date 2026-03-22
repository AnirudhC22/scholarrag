"""
PDF Processor
------------
Handles PDF text extraction, section detection, and chunking.
Uses PyMuPDF (fitz) as primary extractor with pdfplumber as fallback.
"""

import fitz  # PyMuPDF
import pdfplumber
import re
import os
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import hashlib


# ─── Section header patterns ───────────────────────────────────────────────
SECTION_PATTERNS = [
    r"^\d+[\.\s]+[A-Z]",          # "1. Introduction" or "1 Introduction"
    r"^[A-Z][A-Z\s]{3,30}$",     # "ABSTRACT", "CONCLUSION"
    r"^(Abstract|Introduction|Related Work|Methodology|Method|"
    r"Experiment|Results|Discussion|Conclusion|Limitations|"
    r"References|Acknowledgment)",
]

KNOWN_SECTIONS = [
    "abstract", "introduction", "related work", "background",
    "literature review", "methodology", "method", "approach",
    "experiment", "experiments", "evaluation", "results",
    "discussion", "conclusion", "limitations", "future work",
    "references", "acknowledgment", "acknowledgements",
    "appendix", "dataset", "datasets", "model", "models",
    "baseline", "baselines", "analysis", "ablation",
]


def extract_text_pymupdf(pdf_path: str) -> List[Dict]:
    """
    Extract text page-by-page using PyMuPDF.
    Returns list of {page_num, text, blocks}.
    """
    pages = []
    try:
        doc = fitz.open(pdf_path)
        for page_num, page in enumerate(doc, start=1):
            text = page.get_text("text")
            blocks = page.get_text("blocks")  # [(x0, y0, x1, y1, text, block_no, block_type)]
            pages.append({
                "page_num": page_num,
                "text": text,
                "blocks": blocks,
            })
        doc.close()
    except Exception as e:
        print(f"[PyMuPDF] Error on {pdf_path}: {e}")
    return pages


def extract_text_pdfplumber(pdf_path: str) -> List[Dict]:
    """
    Fallback extractor using pdfplumber.
    """
    pages = []
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page_num, page in enumerate(pdf.pages, start=1):
                text = page.extract_text() or ""
                pages.append({"page_num": page_num, "text": text, "blocks": []})
    except Exception as e:
        print(f"[pdfplumber] Error on {pdf_path}: {e}")
    return pages


def detect_section(line: str) -> Optional[str]:
    """
    Returns section label if the line looks like a section header.
    """
    clean = line.strip().lower()
    for section in KNOWN_SECTIONS:
        if clean.startswith(section) and len(clean) <= len(section) + 20:
            return section.title()
    for pat in SECTION_PATTERNS:
        if re.match(pat, line.strip()):
            return line.strip()
    return None


def chunk_text(
    pages: List[Dict],
    chunk_size: int = 500,
    chunk_overlap: int = 100,
    paper_id: str = "",
    paper_title: str = "",
) -> List[Dict]:
    """
    Splits page text into overlapping chunks with metadata.
    Returns list of chunk dicts:
        {chunk_id, paper_id, paper_title, page_num, section, text, char_start}
    """
    chunks = []
    chunk_idx = 0
    current_section = "Unknown"

    for page in pages:
        text = page["text"]
        page_num = page["page_num"]
        lines = text.split("\n")

        # Detect section changes
        for line in lines:
            detected = detect_section(line)
            if detected:
                current_section = detected

        # Sliding window chunking
        words = text.split()
        if not words:
            continue

        i = 0
        while i < len(words):
            chunk_words = words[i: i + chunk_size]
            chunk_text_str = " ".join(chunk_words)
            if len(chunk_text_str.strip()) < 50:
                i += chunk_size - chunk_overlap
                continue

            chunk_id = f"{paper_id}_p{page_num}_c{chunk_idx}"
            chunks.append({
                "chunk_id": chunk_id,
                "paper_id": paper_id,
                "paper_title": paper_title,
                "page_num": page_num,
                "section": current_section,
                "text": chunk_text_str,
                "char_start": i,
            })
            chunk_idx += 1
            i += chunk_size - chunk_overlap

    return chunks


def process_pdf(pdf_path: str, paper_title: str = "") -> Tuple[List[Dict], Dict]:
    """
    Full pipeline: extract → chunk → return (chunks, metadata).

    metadata includes:
        paper_id, title, num_pages, full_text, sections_found
    """
    pdf_path = str(pdf_path)
    paper_id = hashlib.md5(pdf_path.encode()).hexdigest()[:8]

    if not paper_title:
        paper_title = Path(pdf_path).stem

    # Try PyMuPDF first
    pages = extract_text_pymupdf(pdf_path)
    if not pages or all(not p["text"].strip() for p in pages):
        pages = extract_text_pdfplumber(pdf_path)

    full_text = "\n".join(p["text"] for p in pages)
    num_pages = len(pages)

    # Detect sections present
    sections_found = set()
    for page in pages:
        for line in page["text"].split("\n"):
            sec = detect_section(line)
            if sec:
                sections_found.add(sec)

    chunks = chunk_text(
        pages,
        chunk_size=500,
        chunk_overlap=100,
        paper_id=paper_id,
        paper_title=paper_title,
    )

    metadata = {
        "paper_id": paper_id,
        "title": paper_title,
        "file_path": pdf_path,
        "num_pages": num_pages,
        "num_chunks": len(chunks),
        "full_text": full_text,
        "sections_found": list(sections_found),
    }

    return chunks, metadata


def get_full_text(pdf_path: str) -> str:
    """Quick helper: returns raw full text of PDF."""
    pages = extract_text_pymupdf(pdf_path)
    if not pages:
        pages = extract_text_pdfplumber(pdf_path)
    return "\n".join(p["text"] for p in pages)
