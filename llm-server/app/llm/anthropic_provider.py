"""Anthropic Claude 어댑터 — 모델 확정 시 LLM_MODEL만 지정하면 됨.

사용하려면: pip install anthropic && LLM_PROVIDER=anthropic, ANTHROPIC_API_KEY 설정.
"""
from __future__ import annotations


class AnthropicProvider:
    name = "anthropic"

    def __init__(self, api_key: str, model: str):
        try:
            from anthropic import AsyncAnthropic
        except ImportError as e:  # pragma: no cover
            raise RuntimeError("anthropic 패키지가 필요합니다: pip install anthropic") from e
        if not api_key:
            raise RuntimeError("ANTHROPIC_API_KEY가 설정되지 않았습니다")
        if not model:
            raise RuntimeError("LLM_MODEL이 설정되지 않았습니다 (모델 확정 후 기입)")
        self._client = AsyncAnthropic(api_key=api_key)
        self.model = model

    async def complete_json(self, system: str, user: str) -> str:
        resp = await self._client.messages.create(
            model=self.model,
            max_tokens=1024,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return resp.content[0].text
