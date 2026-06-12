import json
from datetime import datetime
from pathlib import Path
from typing import Any, List

from eval_core.types import ExperimentResult


class Reporter:
    def print_table(self, results: List[ExperimentResult]) -> None:
        print("=" * 60)
        print("SimpleMem Dedup Evaluation - MVP Results")
        print("=" * 60)
        for result in results:
            print(f"\nExperiment: {result.name}")
            print(f"Duration: {result.duration_seconds:.2f}s")
            print("Metrics:")
            for key, value in result.metrics.items():
                print(f"  {key:<30} {self._format_value(value)}")

    def write_json(self, results: List[ExperimentResult], path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "timestamp": datetime.now().isoformat(),
            "results": [self._result_to_dict(r) for r in results],
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

    def _result_to_dict(self, result: ExperimentResult) -> dict:
        return {
            "name": result.name,
            "duration_seconds": result.duration_seconds,
            "metrics": result.metrics,
            "details": result.details,
            "config": result.config,
        }

    def _format_value(self, value: Any) -> str:
        if isinstance(value, float):
            if 0.0 <= value <= 1.0:
                return f"{value:.3f}"
            return f"{value:.3f}"
        return str(value)
