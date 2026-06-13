import sys
from pathlib import Path

import numpy as np
import pytest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).parent))

from eval_core.config import EvalConfig
from eval_core.reporter import Reporter
from eval_core.runner import ExperimentRunner


@pytest.fixture
def eval_config(tmp_path):
    return EvalConfig(
        threshold=0.85,
        strategy="keep_longer",
        output_dir=tmp_path / "eval_results",
        data_dir=tmp_path / "data",
    )


@pytest.fixture
def mock_embedding_model():
    model = Mock()
    model.encode_documents = lambda texts: np.ones((len(texts), 4))
    model.encode_single = lambda text, is_query=False: np.ones(4)
    model.dimension = 4
    return model


@pytest.fixture
def runner(eval_config, mock_embedding_model):
    return ExperimentRunner(eval_config, embedding_model=mock_embedding_model)


@pytest.fixture
def reporter():
    return Reporter()
