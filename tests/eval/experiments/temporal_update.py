# tests/eval/experiments/temporal_update.py
import time
from typing import Any, Optional

import numpy as np

from eval_core.config import EvalConfig
from eval_core.metrics import f1_score
from eval_core.types import ExperimentResult
from core.vector_dedup import deduplicate_entries
from models.memory_entry import MemoryEntry


def _generate_cases():
    return [
        ("I drive a Honda.", "I bought a Tesla yesterday.", "Tesla"),
        ("My favorite color is blue.", "My favorite color is now red.", "red"),
        ("I live in New York.", "I moved to San Francisco.", "San Francisco"),
    ] * 7  # 21 cases total


def _evaluate_strategy(cases, strategy, embedding_model, config):
    correct = 0
    details = []
    for old_text, new_text, latest_fact in cases:
        old = MemoryEntry(lossless_restatement=old_text, keywords=[], timestamp="2025-01-01T10:00:00")
        new = MemoryEntry(lossless_restatement=new_text, keywords=[], timestamp="2025-01-02T10:00:00")
        deduplicate_entries([old, new], embedding_model, threshold=config.threshold, strategy=strategy)
        survivor = old if not old.superseded_by else new
        is_correct = latest_fact.lower() in survivor.lossless_restatement.lower()
        if is_correct:
            correct += 1
        details.append({
            "strategy": strategy,
            "survivor": survivor.lossless_restatement,
            "latest_fact": latest_fact,
            "correct": is_correct,
        })
    accuracy = correct / len(cases) if cases else 0.0
    return accuracy, details


def run(config: EvalConfig, embedding_model: Optional[Any] = None) -> ExperimentResult:
    start = time.time()

    if embedding_model is None:
        from utils.embedding import EmbeddingModel
        embedding_model = EmbeddingModel(model_name=config.embedding_model_name)

    cases = _generate_cases()
    longer_acc, longer_details = _evaluate_strategy(cases, "keep_longer", embedding_model, config)
    newer_acc, newer_details = _evaluate_strategy(cases, "keep_newer", embedding_model, config)

    # QA-style F1 on "What ... now?" answers
    qa_pairs = []
    for old_text, new_text, latest_fact in cases[:5]:
        qa_pairs.append({"question": "What is it now?", "reference": latest_fact})

    metrics = {
        "keep_longer_accuracy": longer_acc,
        "keep_newer_accuracy": newer_acc,
        "accuracy_gap": newer_acc - longer_acc,
    }

    return ExperimentResult(
        name="temporal_update",
        metrics=metrics,
        details=longer_details + newer_details,
        config=config.to_dict(),
        duration_seconds=time.time() - start,
    )
