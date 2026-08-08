"""Anthropic Claude 어댑터 — 모델 확정 시 LLM_MODEL만 지정하면 됨.

사용하려면: pip install anthropic && LLM_PROVIDER=anthropic, ANTHROPIC_API_KEY 설정.
"""
from __future__ import annotations


class AnthropicProvider:
    name = "anthropic"

    def __init__(self, api_key: str, model: str, max_tokens: int = 400):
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
        self.max_tokens = max_tokens

    async def complete_json(self, system: str, user: str) -> str:
        # 시스템 프롬프트는 매 호출 동일 — prompt caching 대상으로 표시.
        # 주의: 최소 캐시 길이는 모델마다 다르다 (Haiku 4.5 = 4096토큰, Sonnet 5 = 1024토큰).
        # 현재 SYSTEM_PROMPT는 약 700토큰이라 어느 쪽도 넘지 못해 실제로는 캐시되지 않는다.
        # 오류는 나지 않으며, 프롬프트가 길어지면 코드 수정 없이 자동으로 효력이 생긴다.
        resp = await self._client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": user}],
        )
        return resp.content[0].text
