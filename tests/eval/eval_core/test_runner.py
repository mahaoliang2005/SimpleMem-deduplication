import numpy as np
from unittest.mock import Mock
from eval_core.config import EvalConfig
from eval_core.runner import ExperimentRunner
from eval_core.types import ExperimentResult


def test_runner_dispatches_known_experiment():
    mock_emb = Mock()
    mock_emb.encode_documents = lambda texts: np.ones((len(texts), 4))
    mock_emb.encode_single = lambda text, is_query=False: np.ones(4)
    mock_emb.dimension = 4
    runner = ExperimentRunner(EvalConfig(), embedding_model=mock_emb)
    result = runner.run("pair_quality")
    assert isinstance(result, ExperimentResult)
    assert result.name == "pair_quality"


def test_runner_raises_on_unknown_experiment():
    runner = ExperimentRunner(EvalConfig())
    try:
        runner.run("unknown")
        assert False, "expected ValueError"
    except ValueError as e:
        assert "unknown" in str(e)
