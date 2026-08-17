"""xAI Grok 어댑터 — LLM_PROVIDER=grok, XAI_API_KEY, LLM_MODEL 설정으로 사용.

xAI API는 OpenAI 호환이지만 세 가지가 다르다.
- `max_tokens`는 deprecated → `max_completion_tokens`를 쓴다
- 모델 ID 체계가 다르다 (grok-4.6 / grok-4.5 / grok-4.3 …)
- **Grok 4.x는 추론이 항상 켜져 있고 끌 수 없다.** 기본 reasoning_effort가 high라
  실측 29초가 걸렸다. 실시간 통화 보호에는 과하므로 기본값을 low로 둔다
  (xAI 문서가 low를 "latency-sensitive agentic use"용으로 권장).
  XAI_REASONING_EFFORT로 조정하고, 빈 값이면 파라미터를 아예 보내지 않는다
  (비추론 모델에서는 이 파라미터가 거부될 수 있다).

의존성을 늘리지 않으려고 openai SDK 대신 이미 쓰고 있는 httpx로 직접 호출한다.
(openai SDK를 쓰려면 base_url="https://api.x.ai/v1"로 초기화하면 동일하게 동작한다)
"""
from __future__ import annotations

import httpx

DEFAULT_BASE_URL = "https://api.x.ai/v1"
# 추론 모델이라 응답이 길어질 수 있다. 클라이언트(15초)보다 넉넉히 두고,
# 초과분은 타임아웃이 아니라 실측값으로 드러나게 한다.
DEFAULT_TIMEOUT_SEC = 60.0


class GrokProvider:
    name = "grok"

    def __init__(
        self,
        api_key: str,
        model: str,
        max_tokens: int = 400,
        base_url: str = DEFAULT_BASE_URL,
        reasoning_effort: str = "low",
        timeout: float = DEFAULT_TIMEOUT_SEC,
        transport: httpx.AsyncBaseTransport | None = None,   # 테스트 주입용
    ):
        if not api_key:
            raise RuntimeError("XAI_API_KEY가 설정되지 않았습니다")
        if not model:
            raise RuntimeError("LLM_MODEL이 설정되지 않았습니다 (예: grok-4.6)")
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
            # xAI에서 max_tokens는 deprecated — max_completion_tokens를 쓴다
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
            raise RuntimeError(
                f"xAI API 오류 {resp.status_code}: {resp.text[:300]}"
            )
        data = resp.json()
        try:
            return data["choices"][0]["message"]["content"] or "{}"
        except (KeyError, IndexError, TypeError) as e:
            raise RuntimeError(f"xAI 응답 형식이 예상과 다릅니다: {str(data)[:300]}") from e

    async def aclose(self) -> None:
        await self._client.aclose()
