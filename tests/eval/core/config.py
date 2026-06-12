from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional


@dataclass
class EvalConfig:
    threshold: float = 0.85
    strategy: str = "keep_longer"
    output_dir: Path = field(default_factory=lambda: Path("./eval_results"))
    judge_model: Optional[str] = None
    embedding_model_name: Optional[str] = None
    n_bootstrap: int = 1000
    confidence: float = 0.95
    random_seed: int = 42
    data_dir: Path = field(
        default_factory=lambda: Path(__file__).parent.parent / "data"
    )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "threshold": self.threshold,
            "strategy": self.strategy,
            "output_dir": str(self.output_dir),
            "judge_model": self.judge_model,
            "embedding_model_name": self.embedding_model_name,
            "n_bootstrap": self.n_bootstrap,
            "confidence": self.confidence,
            "random_seed": self.random_seed,
            "data_dir": str(self.data_dir),
        }
