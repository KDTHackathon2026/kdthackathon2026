"""장애 격리 — 타임아웃 · 재시도 · 서킷 브레이커 · mock 자동 강등."""
import asyncio

import pytest

from app.llm.resilient import ResilientProvider


class _Failing:
    name, model = "flaky", "test-model"

    def __init__(self, fail_times: int = 999, delay: float = 0.0):
        self.calls = 0
        self._fail_times = fail_times
        self._delay = delay

    async def complete_json(self, system: str, user: str) -> str:
        self.calls += 1
        if self._delay:
            await asyncio.sleep(self._delay)
        if self.calls <= self._fail_times:
            raise RuntimeError("업스트림 오류")
        return '{"score": 42, "rationale": "정상", "approach": "-", "script_lines": []}'


def _prompt() -> tuple[str, str]:
    return "system", "[클라이언트 로컬 위험도(참고)] 10점"


@pytest.mark.asyncio
async def test_retry_then_success():
    inner = _Failing(fail_times=1)
    p = ResilientProvider(inner, timeout_sec=1.0, retries=1)
    raw = await p.complete_json(*_prompt())
    assert '"score": 42' in raw
    assert inner.calls == 2, "1회 실패 후 재시도로 성공해야 한다"
    assert p.is_open is False


@pytest.mark.asyncio
async def test_timeout_falls_back_to_mock():
    """느린 공급자는 타임아웃 후 mock으로 강등되지만 응답은 반드시 돌아온다."""
    inner = _Failing(fail_times=0, delay=0.5)
    p = ResilientProvider(inner, timeout_sec=0.05, retries=0)
    raw = await p.complete_json(*_prompt())
    assert '"score"' in raw, "강등되더라도 파싱 가능한 JSON이 나와야 한다"
    assert p.degraded_count == 1


@pytest.mark.asyncio
async def test_circuit_opens_after_threshold_and_skips_inner():
    inner = _Failing()
    p = ResilientProvider(inner, timeout_sec=1.0, retries=0,
                          failure_threshold=2, recovery_sec=60)
    await p.complete_json(*_prompt())
    assert p.is_open is False
    await p.complete_json(*_prompt())
    assert p.is_open is True, "연속 실패 임계치에서 회로가 열려야 한다"

    calls_before = inner.calls
    await p.complete_json(*_prompt())
    assert inner.calls == calls_before, "회로가 열린 동안 실제 공급자를 호출하지 않는다"
    assert p.name.endswith("(degraded→mock)")
    assert p.status()["degraded"] is True


@pytest.mark.asyncio
async def test_circuit_recovers_after_window():
    inner = _Failing(fail_times=2)
    p = ResilientProvider(inner, timeout_sec=1.0, retries=0,
                          failure_threshold=2, recovery_sec=0.05)
    await p.complete_json(*_prompt())
    await p.complete_json(*_prompt())
    assert p.is_open is True

    await asyncio.sleep(0.06)          # 복구 창이 지나면 반개방
    raw = await p.complete_json(*_prompt())
    assert '"score": 42' in raw
    assert p.is_open is False, "성공하면 자동 복구되어야 한다"
    assert p.status()["consecutive_failures"] == 0


@pytest.mark.asyncio
async def test_degraded_provider_name_is_visible():
    """강등 사실을 숨기지 않는다 — 운영이 판정 품질 저하를 알 수 있어야 한다."""
    p = ResilientProvider(_Failing(), timeout_sec=1.0, retries=0, failure_threshold=1)
    assert p.name == "flaky"
    await p.complete_json(*_prompt())
    assert "degraded" in p.name
    assert p.model == "rule-based"
