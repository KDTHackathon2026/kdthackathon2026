"""/ws/session WebSocket 엔드포인트 — 메시지 라우팅."""
from __future__ import annotations

import logging

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from pydantic import ValidationError

from .schemas import (
    ClientEnvelope,
    ErrorMessage,
    EvaluateRequest,
    SessionAck,
    SessionEnd,
    SessionStart,
    Utterance,
)
from .session import CallSession

logger = logging.getLogger("voiceguard.ws")
router = APIRouter()


@router.websocket("/ws/session")
async def ws_session(websocket: WebSocket):
    await websocket.accept()
    assessor = websocket.app.state.assessor
    session: CallSession | None = None

    try:
        while True:
            raw = await websocket.receive_json()
            try:
                msg = ClientEnvelope(root=raw).root
            except ValidationError as e:
                await websocket.send_json(
                    ErrorMessage(code="invalid_message", message=str(e)[:500]).model_dump()
                )
                continue

            if isinstance(msg, SessionStart):
                session = CallSession(session_id=msg.session_id, agent_id=msg.agent_id)
                await websocket.send_json(SessionAck(session_id=msg.session_id).model_dump())

            elif isinstance(msg, Utterance):
                if session is None:
                    await websocket.send_json(
                        ErrorMessage(code="no_session", message="session_start가 필요합니다").model_dump()
                    )
                    continue
                session.add(msg)  # 발화는 무응답 누적 (설계문서 4.2)

            elif isinstance(msg, EvaluateRequest):
                if session is None:
                    await websocket.send_json(
                        ErrorMessage(
                            request_id=msg.request_id, code="no_session",
                            message="session_start가 필요합니다",
                        ).model_dump()
                    )
                    continue
                try:
                    assessment = await assessor.assess(session, msg)
                    await websocket.send_json(assessment.model_dump())
                except Exception:
                    # 평가 실패가 클라이언트 보호 동작을 막지 않도록 error로 회복
                    logger.exception("assessment failed (request_id=%s)", msg.request_id)
                    await websocket.send_json(
                        ErrorMessage(
                            request_id=msg.request_id, code="llm_failure",
                            message="심층 평가에 실패했습니다. 로컬 판단을 유지하십시오.",
                        ).model_dump()
                    )

            elif isinstance(msg, SessionEnd):
                logger.info("session end: %s", session.session_id if session else "?")
                session = None

    except WebSocketDisconnect:
        logger.info("client disconnected")
