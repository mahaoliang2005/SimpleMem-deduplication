# tests/eval/experiments/cross_window.py
import time
from typing import Any, Optional

import numpy as np
from unittest.mock import Mock

from eval_core.config import EvalConfig
from core.memory_builder import MemoryBuilder
from eval_core.types import ExperimentResult
from database.vector_store import VectorStore
from models.memory_entry import Dialogue, MemoryEntry
from utils.llm_client import LLMClient


def _mock_llm_client() -> LLMClient:
    client = Mock(spec=LLMClient)
    client.chat_completion.return_value = """[
      {"lossless_restatement": "User drives a Honda car.", "keywords": ["Honda"], "timestamp": null, "location": null, "persons": ["User"], "entities": ["Honda"], "topic": "car"}
    ]"""
    client.extract_json.return_value = [
        {
            "lossless_restatement": "User drives a Honda car.",
            "keywords": ["Honda"],
            "timestamp": None,
            "location": None,
            "persons": ["User"],
            "entities": ["Honda"],
            "topic": "car",
        }
    ]
    return client


def run(config: EvalConfig, embedding_model: Optional[Any] = None) -> ExperimentResult:
    start = time.time()

    if embedding_model is None:
        from utils.embedding import EmbeddingModel
        embedding_model = EmbeddingModel(model_name=config.embedding_model_name)

    # Ensure mock embedding model has dimension attribute for VectorStore
    if not hasattr(embedding_model, 'dimension') or embedding_model.dimension is None:
        embedding_model.dimension = 4
    elif isinstance(embedding_model, Mock):
        # Mock objects may have special attribute handling, force set it
        object.__setattr__(embedding_model, 'dimension', 4)

    sessions = _generate_cross_window_sessions()
    total_pairs = 0
    intra_window_detected = 0
    cross_window_missed = 0
    details = []

    for idx, dialogues in enumerate(sessions):
        vector_store = VectorStore(db_path=f"./eval_results/_cross_window_{idx}", embedding_model=embedding_model, table_name="eval_cross_window")
        vector_store.clear()
        llm_client = _mock_llm_client()
        builder = MemoryBuilder(llm_client=llm_client, vector_store=vector_store, window_size=4)
        builder.add_dialogues(dialogues, auto_process=True)
        builder.process_remaining()

        survivors = vector_store.get_all_entries()
        # Count detected duplicates: total entries minus survivors (inside a window)
        generated = len(dialogues)  # placeholder count
        detected = generated - len(survivors)
        total_pairs += 1
        intra_window_detected += max(0, detected)
        cross_window_missed += max(0, 1 - detected)
        details.append({
            "session_index": idx,
            "survivor_count": len(survivors),
            "dialogue_count": len(dialogues),
        })

    metrics = {
        "total_duplicate_pairs": total_pairs,
        "intra_window_detected": intra_window_detected,
        "cross_window_missed": cross_window_missed,
        "cross_window_recall": intra_window_detected / total_pairs if total_pairs else 0.0,
    }

    return ExperimentResult(
        name="cross_window",
        metrics=metrics,
        details=details,
        config=config.to_dict(),
        duration_seconds=time.time() - start,
    )


def _generate_cross_window_sessions():
    sessions = []
    for i in range(5):
        dialogues = [
            Dialogue(dialogue_id=0, speaker="user", content="I drive a Honda."),
            Dialogue(dialogue_id=1, speaker="assistant", content="Okay."),
            Dialogue(dialogue_id=2, speaker="user", content="I drive a Honda car."),
            Dialogue(dialogue_id=3, speaker="assistant", content="Got it."),
            Dialogue(dialogue_id=4, speaker="user", content="I still drive the Honda."),
            Dialogue(dialogue_id=5, speaker="assistant", content="Understood."),
            Dialogue(dialogue_id=6, speaker="user", content="My Honda is reliable."),
            Dialogue(dialogue_id=7, speaker="assistant", content="Nice."),
        ]
        sessions.append(dialogues)
    return sessions
