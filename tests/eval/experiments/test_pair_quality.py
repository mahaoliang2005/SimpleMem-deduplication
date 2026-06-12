# tests/eval/experiments/test_pair_quality.py
from unittest.mock import Mock
from eval_core.config import EvalConfig
from experiments.pair_quality import run


def test_pair_quality_returns_metrics():
    cfg = EvalConfig()
    mock_emb = Mock()
    mock_emb.encode_documents.return_value = Mock()
    # Use a fake embedding model that encodes identical vectors for any input.
    import numpy as np
    mock_emb.encode_documents = lambda texts: np.ones((len(texts), 4))
    result = run(cfg, embedding_model=mock_emb)
    assert result.name == "pair_quality"
    assert "pair_precision" in result.metrics
    assert "pair_recall" in result.metrics
    assert result.duration_seconds >= 0
