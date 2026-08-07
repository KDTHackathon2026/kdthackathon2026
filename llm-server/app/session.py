"""통화 세션 상태 — 발화 누적과 맥락 창 관리."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

from .schemas import Utterance


@dataclass
class CallSession:
    session_id: str
    agent_id: str = ""
    prev_level: int = 0  # 서버 판정 히스테리시스용
    utterances: deque[Utterance] = field(default_factory=lambda: deque(maxlen=500))

    def add(self, utt: Utterance) -> None:
        self.utterances.append(utt)

    def context_window(self, limit: int) -> list[Utterance]:
        return list(self.utterances)[-limit:]

    def transcript_text(self, limit: int) -> str:
        """LLM 프롬프트용 대화 텍스트 (로컬 판정 신호 주석 포함)."""
        lines: list[str] = []
        for u in self.context_window(limit):
            who = "고객" if u.speaker == "customer" else "상담사"
            flags: list[str] = []
            if u.toxicity.is_toxic:
                cats = ",".join(u.toxicity.hard_categories) or "일반"
                flags.append(f"유해판정({cats}, {u.toxicity.score:.2f})")
            if u.emotion.rms_spike:
                flags.append("음량급증")
            if u.emotion.interruption:
                flags.append("말끊김")
            if u.emotion.speech_rate_sps and u.emotion.speech_rate_sps >= 6.5:
                flags.append(f"발화속도급증({u.emotion.speech_rate_sps:.1f}sps)")
            note = f"  [{' / '.join(flags)}]" if flags else ""
            lines.append(f"#{u.seq} {who}: {u.text}{note}")
        return "\n".join(lines)

    def latest_local_risk(self) -> float:
        if not self.utterances:
            return 0.0
        return self.utterances[-1].local_risk.score
