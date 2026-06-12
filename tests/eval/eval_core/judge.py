from typing import Optional

from utils.llm_client import LLMClient


class DuplicateJudge:
    def __init__(self, llm_client: Optional[LLMClient] = None):
        self.llm_client = llm_client or LLMClient()

    def is_duplicate(self, entry_a: str, entry_b: str, max_retries: int = 3) -> bool:
        prompt = self._build_prompt(entry_a, entry_b)
        messages = [
            {
                "role": "system",
                "content": "You are a precise duplicate detector. Decide if two memory entries express the same fact.",
            },
            {"role": "user", "content": prompt},
        ]
        for attempt in range(max_retries):
            try:
                response = self.llm_client.chat_completion(
                    messages, temperature=0.1, response_format={"type": "json_object"}
                )
                result = self.llm_client.extract_json(response)
                return bool(result.get("duplicate", False))
            except Exception as e:
                print(f"Judge attempt {attempt + 1}/{max_retries} failed: {e}")
        return False

    def _build_prompt(self, entry_a: str, entry_b: str) -> str:
        return f"""Determine whether the following two memory entries are duplicates.
Two entries are duplicates if they express the same core fact, even if wording differs.
They are NOT duplicates if one updates the other (e.g., "I drive a Honda" vs "I bought a Tesla").

Entry A: {entry_a}
Entry B: {entry_b}

Return JSON:
{{"duplicate": true/false, "reason": "short explanation"}}
"""
