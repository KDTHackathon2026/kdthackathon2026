"""장애 격리 래퍼 — 타임아웃 · 재시도 · 서킷 브레이커 + mock 자동 강등.

시연 중 API 지연·장애 한 번으로 화면이 멈추는 것을 막는 보험이다. 원칙은 두 가지.

1. **응답은 반드시 돌아온다.** 실제 공급자가 죽어도 mock 규칙 판정으로 강등해
   `assessment`를 계속 내보낸다. 클라이언트 화면이 공백으로 남지 않는다.
2. **강등 사실을 숨기지 않는다.** 직전 응답이 mock에서 나왔다면 `llm.provider`가
   `...(degraded→mock)`으로 나가고 `/health`·`/metrics`에도 노출된다. 판정 품질이
   떨어진 상태임을 운영이 알아야 한다.

회로 상태
---------
    closed  ──(연속 실패 threshold)──▶ open
      ▲                                 │ recovery_sec 경과
      │                                 ▼
      └──(성공)── half_open ◀───────────┘
                    │
                    └──(실패)──▶ open  (창을 다시 연다)

half_open을 명시적 상태로 둔다. 시간만으로 `is_open`을 계산하면, 반개방 탐침이 실패해도
`_opened_at`이 갱신되지 않아 회로가 영원히 닫힌 것처럼 보이고 매 요청이 죽은 API를
때리게 된다.
"""
from __future__ import annotations

import asyncio
import logging
import time

from .base import LLMProvider
from .mock import MockProvider

logger = logging.getLogger("voiceguard.llm")

CLOSED, OPEN, HALF_OPEN = "closed", "open", "half_open"


class ResilientProvider:
    def __init__(
        self,
        inner: LLMProvider,
        timeout_sec: float = 8.0,
        retries: int = 1,
        failure_threshold: int = 3,
        recovery_sec: float = 60.0,
    ):
        self._inner = inner
        self._fallback = MockProvider()
        self._timeout = timeout_sec
        self._retries = max(0, retries)
        self._threshold = max(1, failure_threshold)
        self._recovery = recovery_sec

        self._state = CLOSED
        self._opened_at: float | None = None
        self._consecutive_failures = 0
        self._last_degraded = False    # 직전 응답이 mock에서 나왔는가
        self.degraded_count = 0

    # ── LLMProvider 계약 ──────────────────────────────────────────
    @property
    def name(self) -> str:
        """직전 응답의 출처를 그대로 말한다 — assessment·DB·증거 패키지에 이 값이 박힌다."""
        return f"{self._inner.name}(degraded→mock)" if self._last_degraded else self._inner.name

    @property
    def model(self) -> str:
        return self._fallback.model if self._last_degraded else self._inner.model

    @property
    def is_open(self) -> bool:
        """회로가 열린 상태인가. 상태 전이는 호출 시점에만 일어난다(플래핑 방지)."""
        return self._state == OPEN

    @property
    def inner_name(self) -> str:
        return self._inner.name

    async def complete_json(self, system: str, user: str) -> str:
        if self._state == OPEN and self._recovery_elapsed():
            self._state = HALF_OPEN
            logger.info("LLM 서킷 반개방 — %s로 1회 탐침합니다", self._inner.name)

        if self._state == OPEN:
            return await self._degrade(system, user)

        last_exc: Exception | None = None
        for attempt in range(self._retries + 1):
            try:
                raw = await asyncio.wait_for(
                    self._inner.complete_json(system, user), timeout=self._timeout
                )
            except asyncio.CancelledError:
                # 취소는 공급자 장애가 아니다 — 실패 카운트를 오염시키지 않는다
                raise
            except Exception as e:  # TimeoutError 포함
                last_exc = e
                if attempt < self._retries:
                    await asyncio.sleep(0.5 * (2 ** attempt))
                continue
            self._on_success()
            self._last_degraded = False
            return raw

        self._on_failure(last_exc)
        return await self._degrade(system, user)

    async def _degrade(self, system: str, user: str) -> str:
        self.degraded_count += 1
        self._last_degraded = True
        return await self._fallback.complete_json(system, user)

    async def aclose(self) -> None:
        closer = getattr(self._inner, "aclose", None)
        if closer is not None:
            await closer()

    # ── 회로 상태 ────────────────────────────────────────────────
    def _recovery_elapsed(self) -> bool:
        return self._opened_at is not None and \
            time.monotonic() - self._opened_at >= self._recovery

    def _on_success(self) -> None:
        if self._state != CLOSED:
            logger.info("LLM 공급자 복구 — %s 정상 응답 재개", self._inner.name)
        self._state = CLOSED
        self._opened_at = None
        self._consecutive_failures = 0

    def _on_failure(self, exc: Exception | None) -> None:
        self._consecutive_failures += 1
        was_probe = self._state == HALF_OPEN
        logger.warning(
            "LLM 호출 실패 %d/%d (%s)%s — mock으로 응답합니다",
            self._consecutive_failures, self._threshold,
            exc.__class__.__name__ if exc else "unknown",
            " [반개방 탐침]" if was_probe else "",
        )
        # 반개방 탐침이 실패하면 즉시 회로를 다시 연다(창을 새로 시작).
        if was_probe or self._consecutive_failures >= self._threshold:
            self._state = OPEN
            self._opened_at = time.monotonic()
            logger.error(
                "LLM 서킷 브레이커 개방 — %.0f초간 mock으로 강등합니다 (연속 실패 %d회)",
                self._recovery, self._consecutive_failures,
            )

    def status(self) -> dict:
        return {
            "provider": self.inner_name,
            "circuit": self._state,
            "degraded": self._state != CLOSED,       # 회로가 닫히지 않았으면 정상이 아니다
            "last_response_degraded": self._last_degraded,
            "consecutive_failures": self._consecutive_failures,
            "degraded_responses": self.degraded_count,
        }
