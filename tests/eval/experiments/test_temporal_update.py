# tests/eval/experiments/test_temporal_update.py
import numpy as np
from unittest.mock import Mock
from eval_core.config import EvalConfig
from experiments.temporal_update import run


def test_temporal_update_returns_metrics():
    cfg = EvalConfig()
    mock_emb = Mock()
    mock_emb.encode_documents = lambda texts: np.ones((len(texts), 4))
    result = run(cfg, embedding_model=mock_emb)
    assert result.name == "temporal_update"
    assert "keep_longer_accuracy" in result.metrics
    assert "keep_newer_accuracy" in result.metrics
