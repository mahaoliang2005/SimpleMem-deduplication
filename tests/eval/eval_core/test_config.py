from pathlib import Path
from eval_core.config import EvalConfig


def test_default_config_values():
    cfg = EvalConfig()
    assert cfg.threshold == 0.85
    assert cfg.strategy == "keep_longer"
    assert cfg.output_dir == Path("./eval_results")
    assert cfg.judge_model is None
    assert cfg.n_bootstrap == 1000


def test_config_to_dict_serializes_paths():
    cfg = EvalConfig(output_dir=Path("/tmp/out"))
    d = cfg.to_dict()
    assert d["output_dir"] == "/tmp/out"
    assert d["threshold"] == 0.85
