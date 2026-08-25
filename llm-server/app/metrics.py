"""관측성 — 평가 지표 집계 (`GET /metrics`).

발표에서 "평균 응답 X초, p95 Y초"를 근거를 갖고 말하기 위한 최소 구성이다.
외부 의존 없이 메모리 링버퍼에 지연시간을 모아 분위수를 계산한다.
프로세스 재시작 시 초기화되므로 리허설 단위 측정용이다.
"""
from __future__ import annotations

import threading
from collections import Counter, deque


class Metrics:
    def __init__(self, window: int = 2000):
        self._lock = threading.Lock()
        self._latencies: deque[int] = deque(maxlen=window)
        self.evaluations = 0
        self.failures = 0
        self.superseded = 0
        self.guardrail_exempt = 0
        self.interrupts = 0
        self.verifications = Counter()      # uphold / downgrade
        self.levels = Counter()             # 단계별 판정 분포
        self.reasons = Counter()            # 트리거 사유 분포

    def record_assessment(self, level: int, latency_ms: int, reason: str,
                          call_interrupt: bool, guardrail_exempt: bool,
                          verification: str | None) -> None:
        with self._lock:
            self.evaluations += 1
            self._latencies.append(int(latency_ms))
            self.levels[level] += 1
            self.reasons[reason] += 1
            if call_interrupt:
                self.interrupts += 1
            if guardrail_exempt:
                self.guardrail_exempt += 1
            if verification:
                self.verifications[verification] += 1

    def record_failure(self) -> None:
        with self._lock:
            self.failures += 1

    def record_superseded(self) -> None:
        with self._lock:
            self.superseded += 1

    @staticmethod
    def _pct(sorted_vals: list[int], p: float) -> int:
        if not sorted_vals:
            return 0
        k = max(0, min(len(sorted_vals) - 1, round((len(sorted_vals) - 1) * p)))
        return sorted_vals[k]

    def snapshot(self) -> dict:
        with self._lock:
            vals = sorted(self._latencies)
            # 분모는 '시도한 평가 수'다. 성공만 세면 전부 실패한 상태가 0%로 보인다.
            attempts = self.evaluations + self.failures
            return {
                "evaluations": self.evaluations,
                "attempts": attempts,
                "failures": self.failures,
                "failure_rate": round(self.failures / attempts, 4) if attempts else 0.0,
                "superseded": self.superseded,
                "call_interrupts": self.interrupts,
                "guardrail_exempt": self.guardrail_exempt,
                # 지연 분위수는 성공한 평가만 반영한다 — 실패·타임아웃은 여기 없다.
                # 서버가 아플 때 p95가 오히려 좋아 보일 수 있으므로 failure_rate와 함께 볼 것.
                "latency_ms": {
                    "count": len(vals),
                    "avg": round(sum(vals) / len(vals)) if vals else 0,
                    "p50": self._pct(vals, 0.50),
                    "p95": self._pct(vals, 0.95),
                    "p99": self._pct(vals, 0.99),
                    "max": vals[-1] if vals else 0,
                },
                "levels": {str(k): v for k, v in sorted(self.levels.items())},
                "reasons": dict(self.reasons),
                "verifications": dict(self.verifications),
            }
