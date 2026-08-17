"""Anthropic Claude 어댑터 — 모델 확정 시 LLM_MODEL만 지정하면 됨.

사용하려면: pip install anthropic && LLM_PROVIDER=anthropic, ANTHROPIC_API_KEY 설정.

지연시간 최적화:
- max_tokens 상한을 설정값(LLM_MAX_TOKENS)으로 제한 — 출력 토큰 수가 지연의 주 요인
- 시스템 프롬프트에 prompt caching 표시 (아래 주의 참고)

prompt caching 주의:
캐시가 걸리려면 프롬프트가 모델별 최소 길이를 넘어야 한다 (Haiku 4.5 = 4096토큰,
Sonnet 5 = 1024토큰). 현재 SYSTEM_PROMPT는 약 700토큰이라 어느 기준도 넘지 못해
**실제로는 캐시되지 않는다.** 오류는 나지 않으며 요청은 정상 처리된다.
프롬프트가 길어지거나 캐시 최소치가 낮은 모델로 바꾸면 코드 수정 없이 효력이 생긴다.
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
            # 시스템 프롬프트는 매 호출 동일 → 캐시 대상으로 표시 (모듈 docstring의 주의 참고)
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": user}],
        )
        return resp.content[0].text
