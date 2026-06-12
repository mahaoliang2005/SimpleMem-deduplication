# tests/eval/experiments/test_threshold_sweep.py
import numpy as np
from unittest.mock import Mock
from eval_core.config import EvalConfig
from experiments.threshold_sweep import run


def test_threshold_sweep_returns_rows():
    cfg = EvalConfig()
    mock_emb = Mock()
    mock_emb.encode_documents = lambda texts: np.ones((len(texts), 4))
    result = run(cfg, embedding_model=mock_emb)
    assert result.name == "threshold_sweep"
    assert "rows" in result.metrics
    assert len(result.metrics["rows"]) == 6
