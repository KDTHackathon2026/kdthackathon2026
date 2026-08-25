"""통화 세션 상태 — 발화 누적과 맥락 창 관리, 그리고 세션 레지스트리."""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

from .schemas import Utterance
from .storage import Storage

logger = logging.getLogger("voiceguard.session")


@dataclass
class CallSession:
    """한 통화(=한 session_id)의 누적 상태.

    발화는 seq를 키로 보관한다. 재연결한 클라이언트가 최근 발화를 재전송해도
    같은 seq는 덮어써지므로 전사에 같은 문장이 두 번 실리지 않는다.
    """
    session_id: str
    agent_id: str = ""
    prev_level: int = 0  # 서버 판정 히스테리시스용
    max_utterances: int = 500
    # 클라이언트가 받겠다고 선언한 선택적 메시지 타입 (session_start.meta.accepts).
    # 선언하지 않은 클라이언트에는 새 타입을 보내지 않는다 — 전방 호환의 실질적 보장.
    accepts: set = field(default_factory=set)
    last_seen: float = field(default_factory=time.monotonic)
    _utts: dict[int, Utterance] = field(default_factory=dict)

    def add(self, utt: Utterance) -> None:
        self._utts[utt.seq] = utt          # 같은 seq 재수신 시 갱신(멱등)
        if len(self._utts) > self.max_utterances:
            for seq in sorted(self._utts)[: len(self._utts) - self.max_utterances]:
                del self._utts[seq]
        self.touch()

    def touch(self) -> None:
        self.last_seen = time.monotonic()

    @property
    def utterance_count(self) -> int:
        return len(self._utts)

    def context_window(self, limit: int) -> list[Utterance]:
        return [self._utts[s] for s in sorted(self._utts)][-limit:]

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
        if not self._utts:
            return 0.0
        return self._utts[max(self._utts)].local_risk.score


class SessionRegistry:
    """session_id로 통화 세션을 찾아주는 보관소.

    같은 session_id로 다시 접속하면 메모리에 남아 있던 세션을 그대로 이어받고,
    메모리에 없으면(프로세스 재시작 등) DB에서 최근 발화를 읽어 맥락을 복원한다.
    """

    def __init__(self, storage: Storage | None, context_window: int,
                 max_utterances: int = 500, ttl_sec: int = 1800):
        self._storage = storage
        self._window = context_window
        self._max_utts = max_utterances
        self._ttl = ttl_sec
        self._live: dict[str, CallSession] = {}

    async def open(self, session_id: str, agent_id: str, started_at: str = "",
                   accepts: set | None = None) -> tuple[CallSession, int]:
        """세션을 얻는다. 반환값의 두 번째는 '복원된 발화 수'(0이면 새 세션)."""
        sess = self._live.get(session_id)
        if sess is not None:
            sess.touch()
            if agent_id:
                sess.agent_id = agent_id
            sess.accepts = set(accepts or ())
            await self._persist_open(session_id, agent_id, started_at)
            return sess, sess.utterance_count

        sess = CallSession(session_id=session_id, agent_id=agent_id,
                           max_utterances=self._max_utts, accepts=set(accepts or ()))
        restored = 0
        if self._storage is not None:
            try:
                for u in await self._storage.load_utterances(session_id, self._window):
                    sess.add(u)
                sess.prev_level = await self._storage.last_level(session_id)
                restored = sess.utterance_count
            except Exception:
                logger.exception("세션 맥락 복원 실패 (session_id=%s) — 빈 세션으로 시작", session_id)
        self._live[session_id] = sess
        await self._persist_open(session_id, agent_id, started_at)
        if restored:
            logger.info("세션 맥락 복원: %s (발화 %d건)", session_id, restored)
        return sess, restored

    async def _persist_open(self, session_id: str, agent_id: str, started_at: str) -> None:
        if self._storage is None:
            return
        try:
            await self._storage.open_session(session_id, agent_id, started_at)
        except Exception:
            logger.exception("세션 기록 실패 (session_id=%s)", session_id)

    async def close(self, session_id: str, ended_at: str = "") -> None:
        self._live.pop(session_id, None)
        if self._storage is None:
            return
        try:
            await self._storage.close_session(session_id, ended_at)
        except Exception:
            logger.exception("세션 종료 기록 실패 (session_id=%s)", session_id)

    def sweep(self) -> int:
        """TTL이 지난 세션을 메모리에서 내린다(DB 기록은 유지)."""
        now = time.monotonic()
        stale = [sid for sid, s in self._live.items() if now - s.last_seen > self._ttl]
        for sid in stale:
            self._live.pop(sid, None)
        if stale:
            logger.info("유휴 세션 %d건 메모리 해제: %s", len(stale), ", ".join(stale))
        return len(stale)

    @property
    def live_count(self) -> int:
        return len(self._live)
