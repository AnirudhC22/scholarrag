"""
Vector Store
-----------
Manages FAISS index + SentenceTransformer embeddings.
Supports add, search, persist, and load operations.
"""

import os
import json
import pickle
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional, Tuple

# Lazy imports for optional heavy deps
_embedder = None
_faiss = None


def _get_embedder(model_name: str = "all-MiniLM-L6-v2"):
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer
        _embedder = SentenceTransformer(model_name)
    return _embedder


def _get_faiss():
    global _faiss
    if _faiss is None:
        import faiss
        _faiss = faiss
    return _faiss


class VectorStore:
    """
    FAISS-backed vector store with chunk metadata.

    Usage:
        vs = VectorStore()
        vs.add_chunks(chunks)           # List[Dict] from pdf_processor
        results = vs.search(query, k=5)
        vs.save("./data/vectorstore")
        vs.load("./data/vectorstore")
    """

    def __init__(self, embedding_model: str = "all-MiniLM-L6-v2", dim: int = 384):
        self.embedding_model = embedding_model
        self.dim = dim
        self.index = None
        self.chunks: List[Dict] = []  # parallel to FAISS index rows
        self.paper_ids: List[str] = []  # unique paper IDs indexed
        self._init_index()

    def _init_index(self):
        faiss = _get_faiss()
        self.index = faiss.IndexFlatIP(self.dim)  # Inner-product (cosine after L2 norm)

    def _embed(self, texts: List[str]) -> np.ndarray:
        embedder = _get_embedder(self.embedding_model)
        vecs = embedder.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return np.array(vecs, dtype=np.float32)

    def add_chunks(self, chunks: List[Dict]) -> int:
        """
        Add chunks to the index.
        Returns count of chunks added.
        """
        if not chunks:
            return 0

        texts = [c["text"] for c in chunks]
        vecs = self._embed(texts)

        self.index.add(vecs)
        self.chunks.extend(chunks)

        # Track unique paper IDs
        for c in chunks:
            pid = c.get("paper_id", "")
            if pid and pid not in self.paper_ids:
                self.paper_ids.append(pid)

        return len(chunks)

    def remove_paper(self, paper_id: str):
        """
        Remove all chunks belonging to paper_id.
        Rebuilds the index (FAISS doesn't support deletion natively).
        """
        remaining = [c for c in self.chunks if c.get("paper_id") != paper_id]
        self.paper_ids = [pid for pid in self.paper_ids if pid != paper_id]
        self.chunks = []
        self._init_index()
        if remaining:
            texts = [c["text"] for c in remaining]
            vecs = self._embed(texts)
            self.index.add(vecs)
            self.chunks = remaining

    def search(
        self,
        query: str,
        k: int = 5,
        paper_filter: Optional[List[str]] = None,
    ) -> List[Dict]:
        """
        Retrieve top-k chunks most similar to query.

        paper_filter: if provided, only return chunks from those paper_ids.
        Each result dict contains the chunk + 'score' (cosine similarity).
        """
        if self.index is None or self.index.ntotal == 0:
            return []

        q_vec = self._embed([query])
        # Retrieve more than k to allow filtering
        search_k = min(k * 5, self.index.ntotal)
        scores, indices = self.index.search(q_vec, search_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.chunks):
                continue
            chunk = dict(self.chunks[idx])
            chunk["score"] = float(score)

            if paper_filter and chunk.get("paper_id") not in paper_filter:
                continue

            results.append(chunk)
            if len(results) >= k:
                break

        return results

    def get_chunks_by_paper(self, paper_id: str) -> List[Dict]:
        return [c for c in self.chunks if c.get("paper_id") == paper_id]

    def total_chunks(self) -> int:
        return len(self.chunks)

    def save(self, path: str):
        """Persist index + metadata to disk."""
        faiss = _get_faiss()
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(path / "index.faiss"))
        with open(path / "chunks.pkl", "wb") as f:
            pickle.dump(self.chunks, f)
        with open(path / "meta.json", "w") as f:
            json.dump({
                "embedding_model": self.embedding_model,
                "dim": self.dim,
                "paper_ids": self.paper_ids,
            }, f)

    def load(self, path: str) -> bool:
        """Load index + metadata from disk. Returns True if successful."""
        faiss = _get_faiss()
        path = Path(path)
        if not (path / "index.faiss").exists():
            return False
        try:
            self.index = faiss.read_index(str(path / "index.faiss"))
            with open(path / "chunks.pkl", "rb") as f:
                self.chunks = pickle.load(f)
            with open(path / "meta.json", "r") as f:
                meta = json.load(f)
            self.embedding_model = meta.get("embedding_model", self.embedding_model)
            self.dim = meta.get("dim", self.dim)
            self.paper_ids = meta.get("paper_ids", [])
            return True
        except Exception as e:
            print(f"[VectorStore] Load failed: {e}")
            return False
