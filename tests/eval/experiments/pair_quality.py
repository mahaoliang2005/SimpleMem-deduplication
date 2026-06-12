import time
from itertools import combinations
from typing import Any, Dict, Optional, Set, Tuple

import numpy as np

from eval_core.config import EvalConfig
from eval_core.dataset_builder import DatasetBuilder
from eval_core.metrics import entry_store_reduction, pair_precision_recall_f1
from eval_core.types import ExperimentResult
from models.memory_entry import MemoryEntry


def run(config: EvalConfig, embedding_model: Optional[Any] = None) -> ExperimentResult:
    start = time.time()
    builder = DatasetBuilder(data_dir=config.data_dir)
    pairs = builder.load_labeled_pairs()

    if embedding_model is None:
        from utils.embedding import EmbeddingModel
        embedding_model = EmbeddingModel(model_name=config.embedding_model_name)

    true_duplicates: Set[Tuple[str, str]] = set()
    predicted_duplicates: Set[Tuple[str, str]] = set()
    all_pairs: Set[Tuple[str, str]] = set()
    all_entries: list[MemoryEntry] = []
    details = []

    for i, pair in enumerate(pairs):
        a = MemoryEntry(lossless_restatement=pair["entry_a"], keywords=[])
        b = MemoryEntry(lossless_restatement=pair["entry_b"], keywords=[])
        all_entries.extend([a, b])
        key = tuple(sorted([a.entry_id, b.entry_id]))
        all_pairs.add(key)
        if pair["is_duplicate"]:
            true_duplicates.add(key)

        from core.vector_dedup import deduplicate_entries
        deduplicate_entries([a, b], embedding_model, threshold=config.threshold, strategy=config.strategy)
        if b.superseded_by == a.entry_id or a.superseded_by == b.entry_id:
            predicted_duplicates.add(key)

        details.append({
            "pair_index": i,
            "is_duplicate": pair["is_duplicate"],
            "predicted_duplicate": key in predicted_duplicates,
            "entry_a": pair["entry_a"],
            "entry_b": pair["entry_b"],
        })

    metrics = pair_precision_recall_f1(true_duplicates, predicted_duplicates, all_pairs)
    metrics["store_reduction"] = entry_store_reduction(all_entries, all_entries)

    return ExperimentResult(
        name="pair_quality",
        metrics=metrics,
        details=details,
        config=config.to_dict(),
        duration_seconds=time.time() - start,
    )
