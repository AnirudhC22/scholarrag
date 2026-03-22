"""
Statistical Sanity Checker
--------------------------
Heuristic-based analysis of statistical validity in academic papers.
Flags missing p-values, CI, sample size issues, metric inconsistencies, etc.
"""

import re
from typing import Dict, List, Tuple


# ─── Regex patterns ─────────────────────────────────────────────────────────

PVALUE_PATTERN = re.compile(
    r"p\s*[<=>≤≥]\s*0?\.\d+|p-value|statistical(?:ly)?\s+signific",
    re.IGNORECASE,
)
CI_PATTERN = re.compile(
    r"confidence\s+interval|95%\s+CI|\bCI\b|\±|\bstd\s+dev\b|standard\s+deviation|\bSD\b|\bSEM\b",
    re.IGNORECASE,
)
SAMPLE_SIZE_PATTERN = re.compile(
    r"\bn\s*=\s*(\d+)|\bsample\s+size\s*[:=]\s*(\d+)|(\d+)\s+(?:participant|subject|patient|sample|instance|example)s?",
    re.IGNORECASE,
)
METRIC_PATTERN = re.compile(
    r"\b(accuracy|f1(?:-score)?|auc|roc|precision|recall|mae|mse|rmse|bleu|rouge|map|ndcg)\b",
    re.IGNORECASE,
)
BASELINE_PATTERN = re.compile(
    r"\bbaseline|compared?\s+to|outperform|vs\.|versus|state[-\s]of[-\s]the[-\s]art|sota\b",
    re.IGNORECASE,
)
REPRODUCIBILITY_PATTERN = re.compile(
    r"\bcode\s+available|github|open.?source|reproducib|implementation\s+detail|random\s+seed|hyperparameter",
    re.IGNORECASE,
)
ABLATION_PATTERN = re.compile(
    r"\bablation|component\s+analysis|contribution\s+of\s+each",
    re.IGNORECASE,
)
DATASET_SPLIT_PATTERN = re.compile(
    r"\btrain(?:ing)?\s*[/,]\s*(?:valid(?:ation)?|dev)\s*[/,]\s*test|split|k-fold|cross.?validation",
    re.IGNORECASE,
)


def check_statistical_validity(full_text: str) -> Dict:
    """
    Run all statistical sanity checks on paper text.
    Returns a dict with flags, warnings, and a validity score (0-100).
    """
    text = full_text

    # ── Binary flags ──────────────────────────────────────────────────────
    has_pvalue = bool(PVALUE_PATTERN.search(text))
    has_ci = bool(CI_PATTERN.search(text))
    has_baseline = bool(BASELINE_PATTERN.search(text))
    has_reproducibility = bool(REPRODUCIBILITY_PATTERN.search(text))
    has_ablation = bool(ABLATION_PATTERN.search(text))
    has_dataset_split = bool(DATASET_SPLIT_PATTERN.search(text))

    # ── Sample sizes ──────────────────────────────────────────────────────
    sample_matches = SAMPLE_SIZE_PATTERN.findall(text)
    sample_sizes = []
    for match in sample_matches:
        for group in match:
            if group:
                try:
                    sample_sizes.append(int(group))
                except ValueError:
                    pass
    sample_sizes = sorted(set(sample_sizes))
    min_sample = min(sample_sizes) if sample_sizes else None
    has_tiny_sample = bool(min_sample and min_sample < 30)

    # ── Metrics ───────────────────────────────────────────────────────────
    metric_matches = METRIC_PATTERN.findall(text)
    metrics_used = list(set(m.lower() for m in metric_matches))

    # ── Warnings ──────────────────────────────────────────────────────────
    warnings = []
    if not has_pvalue:
        warnings.append("⚠️ No p-values or significance tests detected — statistical significance unclear.")
    if not has_ci:
        warnings.append("⚠️ No confidence intervals or standard deviations reported — variance unknown.")
    if not has_baseline:
        warnings.append("⚠️ No baseline comparisons detected — relative improvement cannot be assessed.")
    if has_tiny_sample:
        warnings.append(f"⚠️ Small sample size detected (n={min_sample}) — results may not generalize.")
    if not has_reproducibility:
        warnings.append("⚠️ No mention of code availability or reproducibility details.")
    if not has_dataset_split:
        warnings.append("⚠️ No clear train/validation/test split mentioned.")
    if not has_ablation:
        warnings.append("ℹ️ No ablation study detected — individual component contributions unclear.")
    if len(metrics_used) == 0:
        warnings.append("⚠️ No standard evaluation metrics (accuracy, F1, AUC, etc.) detected.")

    # ── Validity score (heuristic) ────────────────────────────────────────
    score = 50  # baseline
    if has_pvalue:        score += 10
    if has_ci:            score += 10
    if has_baseline:      score += 10
    if has_reproducibility: score += 8
    if has_ablation:      score += 6
    if has_dataset_split: score += 8
    if len(metrics_used) >= 2: score += 5
    if has_tiny_sample:   score -= 15
    if not has_pvalue and not has_ci: score -= 8

    score = max(0, min(100, score))

    # ── Positives ─────────────────────────────────────────────────────────
    positives = []
    if has_pvalue:         positives.append("✅ Statistical significance tests reported.")
    if has_ci:             positives.append("✅ Confidence intervals / variance reported.")
    if has_baseline:       positives.append("✅ Baseline comparisons present.")
    if has_reproducibility: positives.append("✅ Code or reproducibility details mentioned.")
    if has_ablation:       positives.append("✅ Ablation study present.")
    if has_dataset_split:  positives.append("✅ Dataset splits described.")
    if metrics_used:       positives.append(f"✅ Metrics used: {', '.join(metrics_used[:6])}.")

    return {
        "has_pvalue": has_pvalue,
        "has_ci": has_ci,
        "has_baseline": has_baseline,
        "has_reproducibility": has_reproducibility,
        "has_ablation": has_ablation,
        "has_dataset_split": has_dataset_split,
        "has_tiny_sample": has_tiny_sample,
        "sample_sizes_found": sample_sizes[:10],
        "metrics_used": metrics_used,
        "warnings": warnings,
        "positives": positives,
        "validity_score": score,
    }


def get_validity_label(score: int) -> Tuple[str, str]:
    """Returns (label, color) for validity score."""
    if score >= 80:
        return "Strong", "green"
    elif score >= 60:
        return "Acceptable", "orange"
    elif score >= 40:
        return "Weak", "red"
    else:
        return "Poor", "darkred"


def extract_numeric_results(full_text: str) -> List[Dict]:
    """
    Extract all percentage/decimal results mentioned in the paper.
    Returns list of {value, context}.
    """
    pattern = re.compile(
        r"(accuracy|f1|auc|precision|recall|bleu|rouge|map|ndcg|mae|mse|rmse)"
        r"[^\n]{0,60}?(\d+\.?\d*)\s*(%|percent)?",
        re.IGNORECASE,
    )
    results = []
    for match in pattern.finditer(full_text):
        try:
            val = float(match.group(2))
            results.append({
                "metric": match.group(1).lower(),
                "value": val,
                "unit": match.group(3) or "",
                "context": match.group(0).strip(),
            })
        except ValueError:
            pass
    return results


def reproducibility_checklist(full_text: str) -> Dict[str, bool]:
    """
    Return a reproducibility checklist (inspired by NeurIPS/ICML checklists).
    """
    checks = {
        "Code released":              bool(re.search(r"github|code\s+available|open.?source", full_text, re.I)),
        "Hyperparameters reported":   bool(re.search(r"hyperparameter|learning\s+rate|batch\s+size|epoch", full_text, re.I)),
        "Random seed fixed":          bool(re.search(r"random\s+seed|set\s+seed|reproducib", full_text, re.I)),
        "Dataset publicly available": bool(re.search(r"public(?:ly)?\s+available|open\s+dataset|download", full_text, re.I)),
        "Compute resources stated":   bool(re.search(r"GPU|CPU|memory|VRAM|A100|V100|compute\s+budget", full_text, re.I)),
        "Error bars / std reported":  bool(re.search(r"±|\bstd\b|\bstdev\b|standard\s+deviation|error\s+bar", full_text, re.I)),
        "Train/test split defined":   bool(DATASET_SPLIT_PATTERN.search(full_text)),
        "Baseline clearly defined":   bool(BASELINE_PATTERN.search(full_text)),
    }
    return checks
