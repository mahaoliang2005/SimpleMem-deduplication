from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class ExperimentResult:
    name: str
    metrics: Dict[str, float] = field(default_factory=dict)
    details: List[Dict[str, Any]] = field(default_factory=list)
    config: Dict[str, Any] = field(default_factory=dict)
    duration_seconds: float = 0.0
