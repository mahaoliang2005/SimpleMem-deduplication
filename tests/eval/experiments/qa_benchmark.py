# tests/eval/experiments/qa_benchmark.py
import json
import time
from typing import Any, List, Optional
from unittest.mock import Mock

from core.answer_generator import AnswerGenerator
from eval_core.config import EvalConfig
from eval_core.dataset_builder import DatasetBuilder
from core.hybrid_retriever import HybridRetriever
from eval_core.metrics import bleu1_score, bootstrap_ci, f1_score
from core.memory_builder import MemoryBuilder
from eval_core.types import ExperimentResult
from database.vector_store import VectorStore
from utils.llm_client import LLMClient


def _mock_llm_client() -> LLMClient:
    client = Mock(spec=LLMClient)

    def _chat_completion(messages, **kwargs):
        content = messages[-1].get("content", "")
        if "memory entries" in content or "Dialogues" in content:
            return json.dumps([
                {
                    "lossless_restatement": "User drives a Honda car.",
                    "keywords": ["Honda"],
                    "timestamp": None,
                    "location": None,
                    "persons": ["User"],
                    "entities": ["Honda"],
                    "topic": "car",
                }
            ])
        return json.dumps({"reasoning": "r", "answer": "Tesla"})

    client.chat_completion = _chat_completion
    client.extract_json = lambda response: json.loads(response)
    return client


def _build_and_answer(
    session,
    embedding_model: Any,
    enable_dedup: bool,
    config: EvalConfig,
) -> List[dict]:
    import config as _config
    original_enable_dedup = getattr(_config, "ENABLE_DEDUP", True)
    original_threshold = getattr(_config, "DEDUP_THRESHOLD", 0.85)
    original_strategy = getattr(_config, "DEDUP_STRATEGY", "keep_longer")
    try:
        _config.ENABLE_DEDUP = enable_dedup
        _config.DEDUP_THRESHOLD = config.threshold
        _config.DEDUP_STRATEGY = config.strategy

        vector_store = VectorStore(
            db_path=f"./eval_results/_qa_{'dedup' if enable_dedup else 'nodedup'}_{id(session)}",
            embedding_model=embedding_model,
            table_name="eval_qa",
        )
        vector_store.clear()
        llm_client = _mock_llm_client()
        builder = MemoryBuilder(llm_client=llm_client, vector_store=vector_store, window_size=4)
        builder.add_dialogues(session.dialogues, auto_process=True)
        builder.process_remaining()

        retriever = HybridRetriever(llm_client=llm_client, vector_store=vector_store, enable_planning=False, enable_reflection=False)
        generator = AnswerGenerator(llm_client=llm_client)
        records = []
        for q in session.questions:
            contexts = retriever.retrieve(q.question)
            answer = generator.generate_answer(q.question, contexts)
            records.append({
                "question": q.question,
                "reference": q.reference_answer,
                "prediction": answer,
                "category": q.category,
            })
        return records
    finally:
        _config.ENABLE_DEDUP = original_enable_dedup
        _config.DEDUP_THRESHOLD = original_threshold
        _config.DEDUP_STRATEGY = original_strategy


def run(config: EvalConfig, embedding_model: Optional[Any] = None) -> ExperimentResult:
    start = time.time()

    if embedding_model is None:
        from utils.embedding import EmbeddingModel
        embedding_model = EmbeddingModel(model_name=config.embedding_model_name)

    builder = DatasetBuilder(data_dir=config.data_dir)
    sessions = builder.load_longmemeval()[:3]

    without_records = []
    with_records = []
    for session in sessions:
        without_records.extend(_build_and_answer(session, embedding_model, enable_dedup=False, config=config))
        with_records.extend(_build_and_answer(session, embedding_model, enable_dedup=True, config=config))

    def summarize(records):
        f1s = [f1_score(r["prediction"], r["reference"]) for r in records]
        bleus = [bleu1_score(r["prediction"], r["reference"]) for r in records]
        return {
            "f1_mean": sum(f1s) / len(f1s) if f1s else 0.0,
            "f1_ci": bootstrap_ci(f1s, n_bootstrap=config.n_bootstrap, seed=config.random_seed),
            "bleu1_mean": sum(bleus) / len(bleus) if bleus else 0.0,
            "bleu1_ci": bootstrap_ci(bleus, n_bootstrap=config.n_bootstrap, seed=config.random_seed),
        }

    without = summarize(without_records)
    with_dedup = summarize(with_records)

    metrics = {
        "without_dedup_f1": without["f1_mean"],
        "without_dedup_f1_ci_low": without["f1_ci"][0],
        "without_dedup_f1_ci_high": without["f1_ci"][1],
        "without_dedup_bleu1": without["bleu1_mean"],
        "with_dedup_f1": with_dedup["f1_mean"],
        "with_dedup_f1_ci_low": with_dedup["f1_ci"][0],
        "with_dedup_f1_ci_high": with_dedup["f1_ci"][1],
        "with_dedup_bleu1": with_dedup["bleu1_mean"],
    }

    return ExperimentResult(
        name="qa_benchmark",
        metrics=metrics,
        details=[{"without_dedup": without_records, "with_dedup": with_records}],
        config=config.to_dict(),
        duration_seconds=time.time() - start,
    )
