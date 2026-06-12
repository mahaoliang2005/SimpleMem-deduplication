# tests/eval/experiments/test_cross_window.py
import numpy as np
from unittest.mock import Mock
from eval_core.config import EvalConfig
from experiments.cross_window import run


def test_cross_window_counts_duplicates():
    cfg = EvalConfig()
    mock_emb = Mock()
    mock_emb.encode_documents = lambda texts: np.ones((len(texts), 4))
    mock_emb.dimension = 4
    result = run(cfg, embedding_model=mock_emb)
    assert result.name == "cross_window"
    assert "total_duplicate_pairs" in result.metrics
