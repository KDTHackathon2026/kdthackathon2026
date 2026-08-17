"""OpenAI 어댑터 — LLM_PROVIDER=openai, OPENAI_API_KEY, LLM_MODEL 설정으로 사용.

최신 GPT-5.x 계열은 추론 모델이라 예전 chat completions 관례와 세 가지가 다르다.
- `max_tokens`는 deprecated → `max_completion_tokens` (추론 모델은 전자를 거부한다)
- `reasoning_effort`가 있고 기본값이 켜져 있다. 실시간 통화 판정에는 불필요하므로
  기본을 "none"으로 둔다 (OpenAI 문서가 none을 "latency-critical tasks" 용도로 명시).
  OPENAI_REASONING_EFFORT로 조정하고, 빈 값이면 파라미터를 보내지 않는다
  (비추론 모델은 이 파라미터를 거부할 수 있다).
- **추론 토큰이 출력 한도에 포함된다.** reasoning_effort를 켜둔 채 LLM_MAX_TOKENS가
  작으면 추론이 한도를 다 써서 본문이 빈 채로 돌아온다. 기본 none이면 문제되지 않는다.

grok_provider와 같은 이유로 openai SDK 대신 httpx로 직접 호출한다 — 의존성을
늘리지 않고, 두 어댑터의 동작을 나란히 비교하기도 쉽다.
"""
from __future__ import annotations

import httpx

DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_TIMEOUT_SEC = 60.0


class OpenAIProvider:
    name = "openai"

    def __init__(
        self,
        api_key: str,
        model: str,
        max_tokens: int = 400,
        base_url: str = DEFAULT_BASE_URL,
        reasoning_effort: str = "none",
        timeout: float = DEFAULT_TIMEOUT_SEC,
        transport: httpx.AsyncBaseTransport | None = None,   # 테스트 주입용
    ):
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY가 설정되지 않았습니다")
        if not model:
            raise RuntimeError("LLM_MODEL이 설정되지 않았습니다 (예: gpt-5.6-luna)")
        self.model = model
        self._max_tokens = max_tokens
        self._reasoning_effort = (reasoning_effort or "").strip()
        self._client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            timeout=timeout,
            transport=transport,
        )

    async def complete_json(self, system: str, user: str) -> str:
        payload: dict = {
            "model": self.model,
            # max_tokens는 deprecated이고 추론 모델에서는 거부된다
            "max_completion_tokens": self._max_tokens,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        if self._reasoning_effort:
            payload["reasoning_effort"] = self._reasoning_effort
        resp = await self._client.post("/chat/completions", json=payload)
        if resp.status_code >= 400:
            # 본문을 함께 남겨야 키 오류·모델명 오타를 바로 알 수 있다
            raise RuntimeError(f"OpenAI API 오류 {resp.status_code}: {resp.text[:300]}")
        data = resp.json()
        try:
            return data["choices"][0]["message"]["content"] or "{}"
        except (KeyError, IndexError, TypeError) as e:
            raise RuntimeError(f"OpenAI 응답 형식이 예상과 다릅니다: {str(data)[:300]}") from e

    async def aclose(self) -> None:
        await self._client.aclose()
