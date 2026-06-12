import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from models.memory_entry import MemoryEntry, Dialogue


@dataclass
class BenchmarkQuestion:
    question: str
    reference_answer: str
    category: str


@dataclass
class BenchmarkSession:
    dialogues: List[Dialogue]
    questions: List[BenchmarkQuestion]


class DatasetBuilder:
    def __init__(self, data_dir: Optional[Path] = None):
        self.data_dir = data_dir or Path(__file__).parent.parent / "data"

    def load_labeled_pairs(self) -> List[Dict[str, Any]]:
        path = self.data_dir / "labeled_pairs.jsonl"
        if not path.exists():
            return self._generate_default_labeled_pairs()
        pairs = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    pairs.append(json.loads(line))
        return pairs

    def load_locomo(self, path: Optional[Path] = None) -> List[BenchmarkSession]:
        path = path or self.data_dir / "locomo_subset" / "locomo.json"
        if not path.exists():
            print(f"LOCOMO data not found at {path}. Generate synthetic sessions.")
            return self.generate_synthetic_qa_sessions(n=5)
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        return self._parse_benchmark(raw)

    def load_longmemeval(self, path: Optional[Path] = None) -> List[BenchmarkSession]:
        path = path or self.data_dir / "longmemeval_subset" / "longmemeval.json"
        if not path.exists():
            print(f"LONGMEMEVAL data not found at {path}. Generate synthetic sessions.")
            return self.generate_synthetic_qa_sessions(n=5)
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        return self._parse_benchmark(raw)

    def generate_synthetic_qa_sessions(self, n: int = 5) -> List[BenchmarkSession]:
        sessions = []
        for i in range(n):
            base_time = "2025-01-{day:02d}T10:00:00"
            dialogues = [
                Dialogue(dialogue_id=0, speaker="user", content="I drive a Honda.", timestamp=base_time.format(day=i + 1)),
                Dialogue(dialogue_id=1, speaker="assistant", content="Got it, you drive a Honda."),
                Dialogue(dialogue_id=2, speaker="user", content="I bought a Tesla yesterday.", timestamp=base_time.format(day=i + 2)),
                Dialogue(dialogue_id=3, speaker="assistant", content="Great, you now have a Tesla."),
            ]
            questions = [
                BenchmarkQuestion(
                    question="What car does the user drive now?",
                    reference_answer="Tesla",
                    category="Temporal",
                ),
                BenchmarkQuestion(
                    question="What car did the user drive before?",
                    reference_answer="Honda",
                    category="Temporal",
                ),
            ]
            sessions.append(BenchmarkSession(dialogues=dialogues, questions=questions))
        return sessions

    def _parse_benchmark(self, raw: Any) -> List[BenchmarkSession]:
        sessions = []
        if isinstance(raw, list):
            sessions = [self._parse_session(item) for item in raw]
        elif isinstance(raw, dict) and "sessions" in raw:
            sessions = [self._parse_session(item) for item in raw["sessions"]]
        return [s for s in sessions if s is not None]

    def _parse_session(self, item: Dict[str, Any]) -> Optional[BenchmarkSession]:
        dialogues = [
            Dialogue(
                dialogue_id=d.get("dialogue_id", i),
                speaker=d.get("speaker", "user"),
                content=d.get("content", ""),
                timestamp=d.get("timestamp"),
            )
            for i, d in enumerate(item.get("dialogues", []))
        ]
        questions = [
            BenchmarkQuestion(
                question=q.get("question", ""),
                reference_answer=q.get("answer", ""),
                category=q.get("category", "General"),
            )
            for q in item.get("questions", [])
        ]
        return BenchmarkSession(dialogues=dialogues, questions=questions)

    def _generate_default_labeled_pairs(self) -> List[Dict[str, Any]]:
        return [
            {
                "entry_a": "Alice likes drinking coffee in the morning.",
                "entry_b": "Alice enjoys drinking coffee in the morning.",
                "is_duplicate": True,
            },
            {
                "entry_a": "Bob plays basketball every weekend.",
                "entry_b": "Bob hates playing basketball.",
                "is_duplicate": False,
            },
            {
                "entry_a": "The meeting is scheduled for 3pm today.",
                "entry_b": "The meeting will take place at 3pm.",
                "is_duplicate": True,
            },
            {
                "entry_a": "Charlie works at Google.",
                "entry_b": "Charlie works at Microsoft.",
                "is_duplicate": False,
            },
        ]
