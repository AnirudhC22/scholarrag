"""
Paper Scorer & Ranker (ML Component)
-------------------------------------
Trains a RandomForest classifier/regressor to score papers
using features extracted from the PDF text.

Features:
  - dataset_size (num)
  - num_pages (num)
  - has_pvalue (bool)
  - has_ci (bool)
  - has_baseline (bool)
  - has_ablation (bool)
  - has_reproducibility (bool)
  - num_metrics (num)
  - flesch_reading_ease (num)
  - num_chunks (proxy for paper length)
  - novelty_score (embedding distance from others)

Labels (for demo / manual labeling):
  0 = Weak, 1 = Average, 2 = Strong
"""

import os
import json
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import textstat

try:
    from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import classification_report, accuracy_score
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False


FEATURE_COLS = [
    "num_pages",
    "num_chunks",
    "has_pvalue",
    "has_ci",
    "has_baseline",
    "has_ablation",
    "has_reproducibility",
    "num_metrics",
    "flesch_score",
    "novelty_score",
]

MODEL_PATH = "./data/paper_scorer.pkl"


def extract_features(paper_meta: Dict, stats_result: Dict, novelty_score: float = 0.5) -> Dict:
    """
    Build feature dict for one paper.

    paper_meta: from pdf_processor.process_pdf() — needs num_pages, num_chunks, full_text
    stats_result: from stats_checker.check_statistical_validity()
    novelty_score: float [0,1] computed externally via embedding distances
    """
    full_text = paper_meta.get("full_text", "")
    # Truncate for textstat (faster)
    sample_text = " ".join(full_text.split()[:500])

    try:
        flesch = textstat.flesch_reading_ease(sample_text)
        flesch = max(-100, min(100, flesch))  # clamp
    except Exception:
        flesch = 50.0

    features = {
        "num_pages":          float(paper_meta.get("num_pages", 0)),
        "num_chunks":         float(paper_meta.get("num_chunks", 0)),
        "has_pvalue":         float(stats_result.get("has_pvalue", False)),
        "has_ci":             float(stats_result.get("has_ci", False)),
        "has_baseline":       float(stats_result.get("has_baseline", False)),
        "has_ablation":       float(stats_result.get("has_ablation", False)),
        "has_reproducibility": float(stats_result.get("has_reproducibility", False)),
        "num_metrics":        float(len(stats_result.get("metrics_used", []))),
        "flesch_score":       flesch,
        "novelty_score":      float(novelty_score),
    }
    return features


def compute_novelty_scores(papers_texts: Dict[str, str]) -> Dict[str, float]:
    """
    Compute novelty score for each paper as average cosine distance from all others.
    Higher distance → more novel.

    papers_texts: {paper_id: full_text}
    Returns {paper_id: novelty_score [0,1]}
    """
    if not papers_texts or len(papers_texts) < 2:
        return {pid: 0.5 for pid in papers_texts}

    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("all-MiniLM-L6-v2")
        ids = list(papers_texts.keys())
        # Use first 200 words as paper "fingerprint"
        texts = [" ".join(t.split()[:200]) for t in papers_texts.values()]
        vecs = model.encode(texts, normalize_embeddings=True)
        scores = {}
        for i, pid in enumerate(ids):
            # Average cosine distance from all other papers
            others = [j for j in range(len(ids)) if j != i]
            if others:
                dists = [1.0 - float(np.dot(vecs[i], vecs[j])) for j in others]
                scores[pid] = float(np.mean(dists))
            else:
                scores[pid] = 0.5
        # Normalize to [0, 1]
        vals = list(scores.values())
        mn, mx = min(vals), max(vals)
        if mx > mn:
            scores = {k: (v - mn) / (mx - mn) for k, v in scores.items()}
        return scores
    except Exception as e:
        print(f"[Novelty] Error: {e}")
        return {pid: 0.5 for pid in papers_texts}


def heuristic_score(features: Dict) -> Tuple[float, str]:
    """
    Simple heuristic scoring without ML model.
    Returns (score 0-100, label).
    Used when no trained model is available.
    """
    score = 30.0
    score += features.get("has_pvalue", 0) * 12
    score += features.get("has_ci", 0) * 10
    score += features.get("has_baseline", 0) * 10
    score += features.get("has_ablation", 0) * 8
    score += features.get("has_reproducibility", 0) * 8
    score += min(features.get("num_metrics", 0), 5) * 2
    score += min(features.get("num_pages", 0), 20) * 0.5
    score += features.get("novelty_score", 0.5) * 10

    # Flesch reading ease: 60-70 is ideal academic prose
    flesch = features.get("flesch_score", 50)
    if 40 <= flesch <= 80:
        score += 5

    score = max(0, min(100, score))

    if score >= 70:
        label = "Strong"
    elif score >= 45:
        label = "Average"
    else:
        label = "Weak"

    return score, label


class PaperScorer:
    """
    ML-based paper scorer using RandomForest.
    Falls back to heuristic scoring if no model is trained.
    """

    def __init__(self):
        self.model = None
        self.scaler = StandardScaler() if SKLEARN_AVAILABLE else None
        self.is_trained = False
        self._try_load()

    def _try_load(self):
        if Path(MODEL_PATH).exists():
            try:
                with open(MODEL_PATH, "rb") as f:
                    data = pickle.load(f)
                self.model = data["model"]
                self.scaler = data["scaler"]
                self.is_trained = True
            except Exception:
                pass

    def score_paper(self, features: Dict) -> Tuple[float, str, Dict]:
        """
        Score a single paper.
        Returns (score [0-100], label, details_dict).
        """
        if self.is_trained and SKLEARN_AVAILABLE:
            return self._ml_score(features)
        else:
            score, label = heuristic_score(features)
            return score, label, {"method": "heuristic", "score": score}

    def _ml_score(self, features: Dict) -> Tuple[float, str, Dict]:
        fv = np.array([[features.get(c, 0.0) for c in FEATURE_COLS]])
        fv_scaled = self.scaler.transform(fv)
        proba = self.model.predict_proba(fv_scaled)[0]
        pred_class = self.model.predict(fv_scaled)[0]
        labels = ["Weak", "Average", "Strong"]
        label = labels[int(pred_class)]
        # Score = weighted average: Weak=25, Average=60, Strong=90
        score = proba[0] * 25 + proba[1] * 60 + proba[2] * 90
        importance = {}
        if hasattr(self.model, "feature_importances_"):
            for feat, imp in zip(FEATURE_COLS, self.model.feature_importances_):
                importance[feat] = round(float(imp), 4)
        return score, label, {"method": "ml", "probabilities": proba.tolist(), "importance": importance}

    def train(self, training_data: List[Dict]) -> Dict:
        """
        Train the scorer from labeled examples.

        training_data: List of dicts:
          {"features": {...}, "label": 0|1|2}
          where 0=Weak, 1=Average, 2=Strong

        Returns training report dict.
        """
        if not SKLEARN_AVAILABLE:
            return {"error": "scikit-learn not installed"}
        if len(training_data) < 5:
            return {"error": "Need at least 5 labeled examples to train"}

        X = np.array([[d["features"].get(c, 0.0) for c in FEATURE_COLS] for d in training_data])
        y = np.array([d["label"] for d in training_data])

        X_scaled = self.scaler.fit_transform(X)

        rf = RandomForestClassifier(n_estimators=100, random_state=42, class_weight="balanced")

        if len(training_data) >= 15:
            X_tr, X_te, y_tr, y_te = train_test_split(X_scaled, y, test_size=0.25, random_state=42)
            rf.fit(X_tr, y_tr)
            preds = rf.predict(X_te)
            report = classification_report(y_te, preds, output_dict=True, zero_division=0)
            acc = accuracy_score(y_te, preds)
        else:
            rf.fit(X_scaled, y)
            cv_scores = cross_val_score(rf, X_scaled, y, cv=3, scoring="accuracy")
            acc = float(cv_scores.mean())
            report = {"cv_accuracy": acc, "cv_std": float(cv_scores.std())}

        self.model = rf
        self.is_trained = True

        # Save
        Path(MODEL_PATH).parent.mkdir(parents=True, exist_ok=True)
        with open(MODEL_PATH, "wb") as f:
            pickle.dump({"model": self.model, "scaler": self.scaler}, f)

        importance = dict(zip(FEATURE_COLS, rf.feature_importances_.tolist()))
        return {
            "accuracy": acc,
            "n_samples": len(training_data),
            "report": report,
            "feature_importance": importance,
        }

    def rank_papers(self, papers_features: Dict[str, Dict]) -> List[Tuple[str, float, str]]:
        """
        Rank multiple papers.
        papers_features: {paper_title: features_dict}
        Returns sorted list of (paper_title, score, label) descending.
        """
        results = []
        for title, feats in papers_features.items():
            score, label, _ = self.score_paper(feats)
            results.append((title, round(score, 1), label))
        return sorted(results, key=lambda x: x[1], reverse=True)
