"""Anthropic Claude 어댑터 — 모델 확정 시 LLM_MODEL만 지정하면 됨.

사용하려면: pip install anthropic && LLM_PROVIDER=anthropic, ANTHROPIC_API_KEY 설정.

지연시간 최적화:
- max_tokens 상한을 설정값(LLM_MAX_TOKENS)으로 제한 — 출력 토큰 수가 지연의 주 요인
- 시스템 프롬프트에 prompt caching 적용 — 두 번째 호출부터 입력 처리 시간·비용 절감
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
        self._max_tokens = max_tokens

    async def complete_json(self, system: str, user: str) -> str:
        resp = await self._client.messages.create(
            model=self.model,
            max_tokens=self._max_tokens,
            # 시스템 프롬프트는 매 호출 동일 → prompt caching으로 재사용
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": user}],
        )
        return resp.content[0].text
