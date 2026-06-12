from typing import Any, Dict, Optional

from eval_core.config import EvalConfig
from eval_core.types import ExperimentResult
from experiments.pair_quality import run as run_pair_quality
from experiments.threshold_sweep import run as run_threshold_sweep
from experiments.cross_window import run as run_cross_window
from experiments.qa_benchmark import run as run_qa_benchmark
from experiments.temporal_update import run as run_temporal_update


class ExperimentRunner:
    _EXPERIMENTS: Dict[str, Any] = {
        "pair_quality": run_pair_quality,
        "threshold_sweep": run_threshold_sweep,
        "cross_window": run_cross_window,
        "qa_benchmark": run_qa_benchmark,
        "temporal_update": run_temporal_update,
    }

    def __init__(self, config: EvalConfig, embedding_model: Optional[Any] = None):
        self.config = config
        self.embedding_model = embedding_model

    def run(self, experiment_name: str) -> ExperimentResult:
        if experiment_name not in self._EXPERIMENTS:
            raise ValueError(f"Unknown experiment: {experiment_name}")
        run_fn = self._EXPERIMENTS[experiment_name]
        return run_fn(self.config, embedding_model=self.embedding_model)

    def list_experiments(self) -> list:
        return list(self._EXPERIMENTS.keys())
