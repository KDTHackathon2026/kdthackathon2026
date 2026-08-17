"""OpenAI 어댑터 — 모델 확정 시 LLM_MODEL만 지정하면 됨.

사용하려면: pip install openai && LLM_PROVIDER=openai, OPENAI_API_KEY 설정.
"""
from __future__ import annotations


class OpenAIProvider:
    name = "openai"

    def __init__(self, api_key: str, model: str, max_tokens: int = 400):
        try:
            from openai import AsyncOpenAI
        except ImportError as e:  # pragma: no cover
            raise RuntimeError("openai 패키지가 필요합니다: pip install openai") from e
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY가 설정되지 않았습니다")
        if not model:
            raise RuntimeError("LLM_MODEL이 설정되지 않았습니다 (모델 확정 후 기입)")
        self._client = AsyncOpenAI(api_key=api_key)
        self.model = model
        self._max_tokens = max_tokens

    async def complete_json(self, system: str, user: str) -> str:
        resp = await self._client.chat.completions.create(
            model=self.model,
            max_tokens=self._max_tokens,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        return resp.choices[0].message.content or "{}"
