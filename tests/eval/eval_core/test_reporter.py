import json
from pathlib import Path
from eval_core.types import ExperimentResult
from eval_core.reporter import Reporter


def test_write_json_creates_report(tmp_path: Path):
    reporter = Reporter()
    results = [
        ExperimentResult(name="pair_quality", metrics={"f1_score": 0.9}, duration_seconds=1.0)
    ]
    out_path = tmp_path / "report.json"
    reporter.write_json(results, out_path)
    data = json.loads(out_path.read_text(encoding="utf-8"))
    assert "timestamp" in data
    assert len(data["results"]) == 1
    assert data["results"][0]["name"] == "pair_quality"
    assert data["results"][0]["metrics"]["f1_score"] == 0.9
