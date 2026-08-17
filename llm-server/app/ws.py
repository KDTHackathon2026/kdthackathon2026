"""/ws/session WebSocket 엔드포인트 — 메시지 라우팅."""
from __future__ import annotations

import asyncio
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


async def _record(coro, err_msg: str, *args) -> None:
    """기록용 코루틴을 취소·예외로부터 보호한 채 실행한다.

    평가 결과는 클라이언트에 먼저 보내고 그 다음 기록한다(보호 동작 우선).
    이때 클라이언트가 곧바로 연결을 끊으면 핸들러 태스크가 취소되면서 기록이
    유실될 수 있다 — shield로 감싸 쓰기는 끝까지 진행시킨다.
    기록 실패는 로그만 남긴다. 저장은 어디까지나 보조 경로다.
    """
    if coro is None:
        return
    try:
        await asyncio.shield(asyncio.ensure_future(coro))
    except asyncio.CancelledError:
        # 연결이 끊겨 대기만 취소됐다. 쓰기 자체는 백그라운드에서 완료된다.
        raise
    except Exception:
        logger.exception(err_msg, *args)


@router.websocket("/ws/session")
async def ws_session(websocket: WebSocket):
    await websocket.accept()
    assessor = websocket.app.state.assessor
    registry = websocket.app.state.registry
    storage = websocket.app.state.storage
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
                # 같은 session_id면 진행 중이던 통화 맥락을 그대로 이어받는다.
                # 메모리에 없으면 DB에서 최근 발화를 복원한다.
                session, restored = await registry.open(
                    msg.session_id, msg.agent_id, msg.started_at
                )
                await websocket.send_json(
                    SessionAck(session_id=msg.session_id, restored_utterances=restored).model_dump()
                )

            elif isinstance(msg, Utterance):
                if session is None:
                    await websocket.send_json(
                        ErrorMessage(code="no_session", message="session_start가 필요합니다").model_dump()
                    )
                    continue
                session.add(msg)  # 발화는 무응답 누적 (설계문서 4.2)
                await _record(storage.save_utterance(session.session_id, msg) if storage else None,
                              "발화 기록 실패 (session=%s seq=%s)", session.session_id, msg.seq)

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
                    await _record(
                        storage.save_assessment(session.session_id, msg.reason, assessment)
                        if storage else None,
                        "평가 기록 실패 (session=%s request_id=%s)",
                        session.session_id, msg.request_id,
                    )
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
                if session is not None:
                    logger.info("session end: %s (발화 %d건)",
                                session.session_id, session.utterance_count)
                    await registry.close(session.session_id, msg.ended_at)
                session = None

    except WebSocketDisconnect:
        # 연결만 끊긴 것이므로 세션은 레지스트리에 남겨 재접속 시 이어받게 한다.
        # (유휴 세션은 TTL 스위퍼가 정리한다)
        logger.info("client disconnected (session=%s)",
                    session.session_id if session else "?")
