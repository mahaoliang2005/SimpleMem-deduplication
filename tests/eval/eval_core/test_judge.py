from unittest.mock import Mock
from eval_core.judge import DuplicateJudge


def test_judge_returns_bool_from_llm():
    mock_client = Mock()
    mock_client.chat_completion.return_value = '{"duplicate": true, "reason": "same meaning"}'
    judge = DuplicateJudge(llm_client=mock_client)
    assert judge.is_duplicate("A", "B") is True


def test_judge_retry_then_fail_open():
    mock_client = Mock()
    mock_client.chat_completion.side_effect = RuntimeError("API down")
    judge = DuplicateJudge(llm_client=mock_client)
    assert judge.is_duplicate("A", "B") is False
