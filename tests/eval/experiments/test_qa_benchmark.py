# tests/eval/experiments/test_qa_benchmark.py
import numpy as np
from unittest.mock import Mock
from eval_core.config import EvalConfig
from experiments.qa_benchmark import run


def test_qa_benchmark_returns_scores():
    cfg = EvalConfig()
    mock_emb = Mock()
    mock_emb.encode_documents = lambda texts: np.ones((len(texts), 4))
    mock_emb.encode_single = lambda text, is_query=False: np.ones(4)
    mock_emb.dimension = 4
    result = run(cfg, embedding_model=mock_emb)
    assert result.name == "qa_benchmark"
    assert "without_dedup_f1" in result.metrics
    assert "with_dedup_f1" in result.metrics
