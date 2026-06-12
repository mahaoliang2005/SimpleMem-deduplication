import time
from copy import deepcopy
from typing import Any, Optional

from eval_core.config import EvalConfig
from eval_core.dataset_builder import DatasetBuilder
from eval_core.metrics import entry_store_reduction, pair_precision_recall_f1
from eval_core.types import ExperimentResult
from core.vector_dedup import deduplicate_entries
from models.memory_entry import MemoryEntry


def run(config: EvalConfig, embedding_model: Optional[Any] = None) -> ExperimentResult:
    start = time.time()
    builder = DatasetBuilder(data_dir=config.data_dir)
    pairs = builder.load_labeled_pairs()

    if embedding_model is None:
        from utils.embedding import EmbeddingModel
        embedding_model = EmbeddingModel(model_name=config.embedding_model_name)

    thresholds = [0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
    rows = []

    for threshold in thresholds:
        true_duplicates = set()
        predicted_duplicates = set()
        all_pairs = set()
        all_entries = []

        for pair in pairs:
            a = MemoryEntry(lossless_restatement=pair["entry_a"], keywords=[])
            b = MemoryEntry(lossless_restatement=pair["entry_b"], keywords=[])
            all_entries.extend([a, b])
            key = tuple(sorted([a.entry_id, b.entry_id]))
            all_pairs.add(key)
            if pair["is_duplicate"]:
                true_duplicates.add(key)

            deduplicate_entries([a, b], embedding_model, threshold=threshold, strategy=config.strategy)
            if b.superseded_by == a.entry_id or a.superseded_by == b.entry_id:
                predicted_duplicates.add(key)

        before_entries = [deepcopy(e) for e in all_entries]
        prf = pair_precision_recall_f1(true_duplicates, predicted_duplicates, all_pairs)
        rows.append({
            "threshold": threshold,
            "precision": prf["pair_precision"],
            "recall": prf["pair_recall"],
            "f1_score": prf["f1_score"],
            "store_reduction": entry_store_reduction(before_entries, all_entries),
        })

    return ExperimentResult(
        name="threshold_sweep",
        metrics={"rows": rows},
        details=[],
        config=config.to_dict(),
        duration_seconds=time.time() - start,
    )
