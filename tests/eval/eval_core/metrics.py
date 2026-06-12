# tests/eval/eval_core/metrics.py
import random
import re
from collections import Counter
from typing import Any, Dict, List, Set, Tuple

from models.memory_entry import MemoryEntry


def pair_precision_recall_f1(
    true_duplicates: Set[Tuple[str, str]],
    predicted_duplicates: Set[Tuple[str, str]],
    all_pairs: Set[Tuple[str, str]],
) -> Dict[str, float]:
    tp = len(true_duplicates & predicted_duplicates)
    fp = len(predicted_duplicates - true_duplicates)
    fn = len(true_duplicates - predicted_duplicates)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    negative_count = max(0, len(all_pairs) - len(true_duplicates))
    fpr = fp / negative_count if negative_count > 0 else 0.0
    return {
        "pair_precision": precision,
        "pair_recall": recall,
        "f1_score": f1,
        "false_positive_rate": fpr,
    }


def entry_store_reduction(
    entries_before: List[MemoryEntry],
    entries_after: List[MemoryEntry],
) -> float:
    if not entries_before:
        return 0.0
    before = len([e for e in entries_before if not e.model_extra or not e.model_extra.get("superseded_by")])
    after = len([e for e in entries_after if not e.model_extra or not e.model_extra.get("superseded_by")])
    return (before - after) / before


def token_reduction(
    entries_before: List[MemoryEntry],
    entries_after: List[MemoryEntry],
) -> float:
    if not entries_before:
        return 0.0
    before_tokens = sum(
        len(e.lossless_restatement.split())
        for e in entries_before
        if not e.model_extra or not e.model_extra.get("superseded_by")
    )
    after_tokens = sum(
        len(e.lossless_restatement.split())
        for e in entries_after
        if not e.model_extra or not e.model_extra.get("superseded_by")
    )
    return (before_tokens - after_tokens) / before_tokens if before_tokens > 0 else 0.0


def _tokenize(text: str) -> List[str]:
    return re.findall(r"\b\w+\b", text.lower())


def f1_score(pred: str, ref: str) -> float:
    pred_tokens = _tokenize(pred)
    ref_tokens = _tokenize(ref)
    if not pred_tokens or not ref_tokens:
        return 0.0
    pred_counts = Counter(pred_tokens)
    ref_counts = Counter(ref_tokens)
    overlap = sum((pred_counts & ref_counts).values())
    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def bleu1_score(pred: str, ref: str) -> float:
    pred_tokens = _tokenize(pred)
    ref_tokens = _tokenize(ref)
    if not pred_tokens or not ref_tokens:
        return 0.0
    clipped = sum((Counter(pred_tokens) & Counter(ref_tokens)).values())
    brevity_penalty = min(1.0, len(pred_tokens) / len(ref_tokens))
    return brevity_penalty * clipped / len(pred_tokens)


def bootstrap_ci(
    scores: List[float],
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> Tuple[float, float]:
    if not scores:
        return (0.0, 0.0)
    rng = random.Random(seed)
    n = len(scores)
    means = []
    for _ in range(n_bootstrap):
        sample = [scores[rng.randint(0, n - 1)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    alpha = 1 - confidence
    lower_idx = int(n_bootstrap * alpha / 2)
    upper_idx = int(n_bootstrap * (1 - alpha / 2))
    return (means[lower_idx], means[upper_idx])
