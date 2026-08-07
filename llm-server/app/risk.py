"""위험 단계 정의 — 웹 프로토타입(voiceguard/index.html)의 값과 공유.

프로토타입의 LEVELS / HYSTERESIS와 반드시 동기화할 것.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class RiskLevel:
    index: int
    name: str
    min_score: int
    recommended_action: str


LEVELS: tuple[RiskLevel, ...] = (
    RiskLevel(0, "정상", 0, "평상 응대 유지"),
    RiskLevel(1, "주의", 25, "진정 유도 화법 제시"),
    RiskLevel(2, "경고", 50, "녹취 고지 + 관리자 알림"),
    RiskLevel(3, "위험", 75, "통화 이관 권고"),
)

HYSTERESIS = 5  # 하향 전환 여유폭 (프로토타입과 동일)


def level_for_score(score: float, prev_level: int | None = None) -> RiskLevel:
    """점수 → 단계. prev_level이 주어지면 하향 시 히스테리시스를 적용한다."""
    new = 0
    for lv in reversed(LEVELS):
        if score >= lv.min_score:
            new = lv.index
            break
    if prev_level is not None and new < prev_level:
        # 하향은 이전 단계 경계보다 HYSTERESIS만큼 더 내려가야 전환
        if score > LEVELS[prev_level].min_score - HYSTERESIS:
            new = prev_level
    return LEVELS[new]


def clamp_score(score: float) -> int:
    return int(max(0, min(100, round(score))))
