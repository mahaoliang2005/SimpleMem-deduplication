# tests/eval/eval_core/test_metrics.py
import pytest
from models.memory_entry import MemoryEntry
from eval_core.metrics import (
    pair_precision_recall_f1,
    entry_store_reduction,
    token_reduction,
    f1_score,
    bleu1_score,
    bootstrap_ci,
)


def test_pair_precision_recall_f1():
    all_pairs = {("a", "b"), ("a", "c"), ("b", "c")}
    true = {("a", "b")}
    pred = {("a", "b"), ("a", "c")}
    result = pair_precision_recall_f1(true, pred, all_pairs)
    assert result["pair_precision"] == pytest.approx(0.5)
    assert result["pair_recall"] == pytest.approx(1.0)
    assert result["f1_score"] == pytest.approx(2 / 3)
    assert result["false_positive_rate"] == pytest.approx(0.5)


def test_entry_store_reduction():
    before = [
        MemoryEntry(lossless_restatement="x"),
        MemoryEntry(lossless_restatement="y"),
    ]
    after = [
        MemoryEntry(lossless_restatement="x"),
        MemoryEntry(lossless_restatement="y", superseded_by="z"),
    ]
    assert entry_store_reduction(before, after) == pytest.approx(0.5)


def test_token_reduction():
    before = [MemoryEntry(lossless_restatement="a b c")]
    after = [MemoryEntry(lossless_restatement="a b c", superseded_by="z")]
    assert token_reduction(before, after) == pytest.approx(1.0)


def test_f1_score():
    assert f1_score("the cat sat", "the cat sat on the mat") == pytest.approx(0.6667, abs=1e-3)


def test_bleu1_score():
    assert bleu1_score("the cat", "the cat sat") == pytest.approx(0.6667, abs=1e-3)


def test_bootstrap_ci():
    scores = [0.1, 0.2, 0.3, 0.4, 0.5]
    lower, upper = bootstrap_ci(scores, n_bootstrap=1000, seed=42)
    assert lower < upper
    assert lower >= 0.1
    assert upper <= 0.5
