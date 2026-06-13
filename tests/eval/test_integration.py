import pytest
from eval_core.runner import ExperimentRunner


def test_runner_runs_all_mvp_experiments(eval_config, mock_embedding_model):
    runner = ExperimentRunner(eval_config, embedding_model=mock_embedding_model)
    for name in runner.list_experiments():
        result = runner.run(name)
        assert result.name == name
        assert result.duration_seconds >= 0
