from eval_core.dataset_builder import DatasetBuilder, BenchmarkSession


def test_load_labeled_pairs_fallback():
    builder = DatasetBuilder()
    pairs = builder.load_labeled_pairs()
    assert len(pairs) >= 4
    assert all("entry_a" in p and "entry_b" in p and "is_duplicate" in p for p in pairs)


def test_generate_synthetic_qa_sessions():
    builder = DatasetBuilder()
    sessions = builder.generate_synthetic_qa_sessions(n=2)
    assert len(sessions) == 2
    assert all(isinstance(s, BenchmarkSession) for s in sessions)
    assert all(len(s.dialogues) > 0 and len(s.questions) > 0 for s in sessions)
