"""관리자 실시간 채널 — 서버 주도 push (`/ws/admin`).

기획서의 프로토콜은 경고(50)에서 관리자 알림, 위험(75)에서 관리자 인계 대기,
90 이상에서 관리자 라우팅으로 이어진다. 이 경로가 서버를 거쳐야 3단말 시연에서
'상담사 PC의 위험 발화 → 관리자 PC가 저절로 뜬다'가 성립한다.

설계 원칙
- **구독은 읽기 전용.** 관리자 채널은 판정을 만들지 않고 받기만 한다. 관리자 화면의
  조작(인계 수락 등)은 별도 경로(REST/전화망 연동)의 몫이다.
- **알림 실패가 상담사 경로를 막지 않는다.** 전송은 개별 예외를 삼키고, 끊긴 소켓은
  조용히 정리한다. 관리자가 아무도 접속하지 않아도 평가는 그대로 진행된다.
- 브로드캐스트 — 관리자 여러 명이 같은 알림을 본다. 센터 단위 필터링은 범위 밖.
"""
from __future__ import annotations

import asyncio
import logging

from .schemas import Assessment

logger = logging.getLogger("voiceguard.admin")


class AdminHub:
    def __init__(self):
        self._clients: set = set()
        self._lock = asyncio.Lock()
        self.sent_count = 0

    async def register(self, websocket) -> None:
        async with self._lock:
            self._clients.add(websocket)
        logger.info("관리자 채널 접속 (현재 %d명)", len(self._clients))

    async def unregister(self, websocket) -> None:
        async with self._lock:
            self._clients.discard(websocket)
        logger.info("관리자 채널 해제 (현재 %d명)", len(self._clients))

    @property
    def client_count(self) -> int:
        return len(self._clients)

    async def broadcast(self, payload: dict) -> None:
        """모든 관리자에게 전송. 끊긴 소켓은 제거하고, 실패는 로그만 남긴다."""
        async with self._lock:
            targets = list(self._clients)
        if not targets:
            return
        dead = []
        for ws in targets:
            try:
                await ws.send_json(payload)
                self.sent_count += 1
            except Exception:
                dead.append(ws)
        if dead:
            async with self._lock:
                for ws in dead:
                    self._clients.discard(ws)
            logger.info("끊긴 관리자 소켓 %d건 정리", len(dead))

    # ── 알림 조립 ────────────────────────────────────────────────

    async def notify_assessment(self, session_id: str, agent_id: str,
                                a: Assessment, excerpt: str) -> None:
        """평가 결과를 관리자에게 전파한다.

        - level >= 2(경고): risk_alert
        - call_interrupt=true: handover_request (인계 요청)
        가드레일로 중단이 억제된 예외군 통화는 인계 요청 대신 우회 안내를 보낸다.
        """
        if a.risk.level < 2 and not a.guardrail.exempt:
            return

        if a.guardrail.exempt:
            await self.broadcast({
                "type": "guardrail_notice",
                "session_id": session_id, "agent_id": agent_id,
                "category": a.guardrail.category,
                "reason": a.guardrail.reason,
                "route_to": a.guardrail.route_to,
                "risk": {"score": a.risk.score, "level": a.risk.level},
            })
            if a.risk.level < 2:
                return

        await self.broadcast({
            "type": "risk_alert",
            "session_id": session_id, "agent_id": agent_id,
            "risk": {
                "score": a.risk.score, "level": a.risk.level,
                "level_name": a.risk.level_name,
                "recommended_action": a.risk.recommended_action,
            },
            "rationale": a.rationale,
            "evidence_spans": [s.model_dump() for s in a.evidence_spans],
            "excerpt": excerpt,
        })

        if a.risk.call_interrupt:
            await self.broadcast({
                "type": "handover_request",
                "session_id": session_id, "agent_id": agent_id,
                "reason": "call_interrupt",
                "risk": {"score": a.risk.score, "level": a.risk.level},
                "context_summary": a.rationale,
                "suggested_opening": (a.response_script.lines or [""])[-1],
            })

    async def notify_session_closed(self, session_id: str, max_score: int,
                                    interrupted: bool) -> None:
        await self.broadcast({
            "type": "session_closed",
            "session_id": session_id,
            "peak_score": max_score,
            "interrupted": interrupted,
            "evidence_url": f"/evidence/{session_id}",
        })
