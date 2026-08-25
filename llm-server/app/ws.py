"""WebSocket 엔드포인트 — `/ws/session`(상담사 클라이언트) · `/ws/admin`(관리자 화면)."""
from __future__ import annotations

import asyncio
import json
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

# 평가 트리거 우선순위 — 값이 클수록 우선. 같은 세션에서 평가가 겹칠 때 무엇을 살릴지 정한다.
TRIGGER_PRIORITY = {"hard_keyword": 3, "manual": 2, "score_threshold": 1, "periodic": 0}

# 관리자 push가 막혀도 평가 경로가 볼모가 되지 않도록 상한을 둔다
ADMIN_PUSH_TIMEOUT_SEC = 3.0

# 클라이언트가 session_start.meta.accepts로 요청할 수 있는 선택적 서버→클라이언트 메시지.
# 요청하지 않은 클라이언트에는 절대 보내지 않는다 — 새 메시지 타입 추가가 기존 러스트
# 클라이언트를 깨뜨리지 않게 하는 장치다(정의서 6절 전방 호환의 실질적 보장).
OPTIONAL_FEATURES = {"assessment_partial"}


# 분리 실행 중인 기록 태스크 보관 — 참조를 놓치면 GC가 태스크를 거둬 쓰기가 사라진다
_BACKGROUND: set[asyncio.Task] = set()


def _record(coro, err_msg: str, *args) -> None:
    """기록용 코루틴을 **분리 실행**한다. 결과를 기다리지 않는다.

    보호 동작이 우선이므로 평가 결과는 클라이언트에 먼저 보내고 기록은 뒤로 미룬다.
    예전에는 `await asyncio.shield(...)`로 기다렸는데, 클라이언트가 곧바로 연결을 끊으면
    대기가 취소되면서 `except Exception`의 귀속 로그(session/seq)를 건너뛰고
    "Task exception was never retrieved"라는 익명 경고만 남았다. 통화 종료 직후의
    마지막 쓰기 — 증거 패키지를 완성하는 바로 그 쓰기 — 가 가장 취소되기 쉬웠다.

    이제는 아예 기다리지 않고 완료 콜백에서 오류를 회수한다. 기록 실패는 로그만 남긴다.
    저장은 어디까지나 보조 경로다.
    """
    if coro is None:
        return
    task = asyncio.ensure_future(coro)
    _BACKGROUND.add(task)

    def _done(t: asyncio.Task) -> None:
        _BACKGROUND.discard(t)
        if t.cancelled():
            return
        exc = t.exception()
        if exc is not None:
            logger.error(err_msg + " — %r", *args, exc)

    task.add_done_callback(_done)


@router.websocket("/ws/admin")
async def ws_admin(websocket: WebSocket):
    """관리자 화면 구독 채널 — 서버가 밀어주는 알림만 받는다.

    수신 메시지는 해석하지 않는다. 관리자 조작(인계 수락 등)은 이 채널의 책임이 아니다.
    """
    await websocket.accept()
    hub = websocket.app.state.admin
    await hub.register(websocket)
    try:
        await websocket.send_json({"type": "admin_ack", "subscribers": hub.client_count})
        while True:
            await websocket.receive_text()   # keepalive — 내용은 무시
    except WebSocketDisconnect:
        pass
    except Exception:
        logger.exception("관리자 채널 오류")
    finally:
        await hub.unregister(websocket)


@router.websocket("/ws/session")
async def ws_session(websocket: WebSocket):
    await websocket.accept()
    state = websocket.app.state
    assessor, registry, storage = state.assessor, state.registry, state.storage
    admin, metrics, settings = state.admin, state.metrics, state.settings
    session: CallSession | None = None

    # 세션당 진행 중인 평가 1건 (single-flight)
    inflight: asyncio.Task | None = None
    inflight_reason: str | None = None
    inflight_request_id: str | None = None

    async def send_partial(partial) -> None:
        await websocket.send_json(partial.model_dump())

    def partial_callback(sess: CallSession):
        """클라이언트가 명시적으로 요청했을 때만 점수 선송신을 켠다."""
        if not settings.partial_assessment:
            return None
        return send_partial if "assessment_partial" in sess.accepts else None

    async def run_evaluation(sess: CallSession, msg: EvaluateRequest) -> None:
        """평가 1건: 판정 → 응답 송신까지만 담당한다.

        관리자 전파·DB 기록 같은 후처리는 응답을 보낸 뒤 **분리 태스크**로 넘긴다.
        예전에는 후처리까지 이 태스크 안에 있어서, 후처리가 느리면(관리자 소켓 지연,
        디스크 지연) 그동안 도착한 상위 트리거가 '이미 응답한' 요청을 취소하고
        같은 request_id로 superseded를 한 번 더 보냈고, 하위 트리거는 진행 중인 평가가
        없는데도 폐기됐다. 응답 송신 = 평가 종료로 경계를 옮겨 둘 다 없앤다.
        """
        try:
            assessment = await assessor.assess(sess, msg, on_partial=partial_callback(sess))
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("assessment failed (request_id=%s)", msg.request_id)
            metrics.record_failure()
            await websocket.send_json(ErrorMessage(
                request_id=msg.request_id, code="llm_failure",
                message="심층 평가에 실패했습니다. 로컬 판단을 유지하십시오.",
            ).model_dump())
            return

        await websocket.send_json(assessment.model_dump())
        # 여기서부터는 취소돼서는 안 된다 — 응답은 이미 나갔다.
        release_inflight()
        _record(_after_response(sess, msg, assessment),
                "평가 후처리 실패 (session=%s request_id=%s)",
                sess.session_id, msg.request_id)

    async def _after_response(sess: CallSession, msg: EvaluateRequest, assessment) -> None:
        """응답 송신 이후의 부수 작업. 실패해도 클라이언트 경로에 영향이 없다."""
        metrics.record_assessment(
            level=assessment.risk.level, latency_ms=assessment.llm.latency_ms,
            reason=msg.reason, call_interrupt=assessment.risk.call_interrupt,
            guardrail_exempt=assessment.guardrail.exempt,
            verification=assessment.llm.verification,
        )
        logger.info(
            "assessment session=%s req=%s reason=%s score=%d level=%d "
            "interrupt=%s guardrail=%s provider=%s latency_ms=%d prompt=%s",
            sess.session_id, msg.request_id, msg.reason, assessment.risk.score,
            assessment.risk.level, assessment.risk.call_interrupt,
            assessment.guardrail.category, assessment.llm.provider,
            assessment.llm.latency_ms, assessment.llm.prompt_version,
        )

        # 관리자 전파 — 느리거나 막힌 관리자 소켓이 서버 평가를 멈추지 못하도록
        # 타임아웃을 씌우고 예외를 삼킨다.
        try:
            await asyncio.wait_for(
                admin.notify_assessment(sess.session_id, sess.agent_id, assessment,
                                        excerpt=sess.transcript_text(3)),
                timeout=ADMIN_PUSH_TIMEOUT_SEC,
            )
        except Exception:
            logger.exception("관리자 알림 실패 (session=%s)", sess.session_id)

        if storage is not None:
            await storage.save_assessment(sess.session_id, msg.reason, assessment)

    def release_inflight() -> None:
        """응답을 보낸 시점에 평가 슬롯을 비운다."""
        nonlocal inflight, inflight_reason, inflight_request_id
        inflight = inflight_reason = inflight_request_id = None

    def on_eval_done(task: asyncio.Task) -> None:
        nonlocal inflight, inflight_reason, inflight_request_id
        if inflight is task:      # 아직 안 비워졌으면(오류·취소 경로) 여기서 비운다
            inflight = inflight_reason = inflight_request_id = None
        # 취소가 아닌 예외는 여기서 회수해 로그를 남긴다.
        # 그러지 않으면 "Task exception was never retrieved" 경고만 뜨고 원인이 묻힌다.
        if not task.cancelled():
            exc = task.exception()
            if exc is not None:
                logger.error("평가 태스크가 예외로 종료: %r", exc, exc_info=exc)

    try:
        while True:
            try:
                raw = await websocket.receive_json()
            except json.JSONDecodeError as e:
                # 파싱 불가 프레임도 회복 가능해야 한다(정의서 4.3).
                # 예전에는 여기서 핸들러가 죽어 연결과 세션이 통째로 날아갔다.
                await websocket.send_json(ErrorMessage(
                    code="invalid_message", message=f"JSON 파싱 실패: {e}"[:500]
                ).model_dump())
                continue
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
                requested = msg.meta.get("accepts") if isinstance(msg.meta, dict) else None
                accepts = {str(x) for x in requested} & OPTIONAL_FEATURES if requested else set()
                if settings.partial_assessment is False:
                    accepts.discard("assessment_partial")
                session, restored = await registry.open(
                    msg.session_id, msg.agent_id, msg.started_at, accepts=accepts
                )
                await websocket.send_json(SessionAck(
                    session_id=msg.session_id, restored_utterances=restored,
                    enabled_features=sorted(accepts),
                ).model_dump())

            elif isinstance(msg, Utterance):
                if session is None:
                    await websocket.send_json(
                        ErrorMessage(code="no_session", message="session_start가 필요합니다").model_dump()
                    )
                    continue
                session.add(msg)  # 발화는 무응답 누적 (설계문서 4.2)
                _record(storage.save_utterance(session.session_id, msg) if storage else None,
                        "발화 기록 실패 (session=%s seq=%s)", session.session_id, msg.seq)

            elif isinstance(msg, EvaluateRequest):
                if session is None:
                    await websocket.send_json(ErrorMessage(
                        request_id=msg.request_id, code="no_session",
                        message="session_start가 필요합니다",
                    ).model_dump())
                    continue

                # ── single-flight: 세션당 평가 1건 ─────────────────────
                # periodic과 hard_keyword가 같은 순간에 겹치면 동일 맥락으로 두 번
                # 호출된다. 격앙 구간에서는 이게 연쇄되므로 우선순위로 정리한다.
                # 트리거 정책 자체는 여전히 클라이언트 소유다 — 서버가 하는 것은
                # '언제 평가할지'가 아니라 '이미 받은 요청들의 실행 스케줄링'뿐이다.
                if settings.single_flight_evaluation and inflight is not None and not inflight.done():
                    new_p = TRIGGER_PRIORITY.get(msg.reason, 0)
                    cur_p = TRIGGER_PRIORITY.get(inflight_reason or "periodic", 0)
                    if new_p > cur_p:
                        logger.info("평가 교체: %s(%s) → %s(%s)",
                                    inflight_request_id, inflight_reason, msg.request_id, msg.reason)
                        superseded_id = inflight_request_id
                        inflight.cancel()
                        metrics.record_superseded()
                        await websocket.send_json(ErrorMessage(
                            request_id=superseded_id, code="superseded",
                            message="더 높은 우선순위의 평가 요청으로 대체되었습니다.",
                        ).model_dump())
                    else:
                        metrics.record_superseded()
                        await websocket.send_json(ErrorMessage(
                            request_id=msg.request_id, code="superseded",
                            message="같은 세션의 평가가 이미 진행 중입니다. 결과를 기다리십시오.",
                        ).model_dump())
                        continue

                task = asyncio.create_task(run_evaluation(session, msg))
                inflight, inflight_reason, inflight_request_id = task, msg.reason, msg.request_id
                task.add_done_callback(on_eval_done)

            elif isinstance(msg, SessionEnd):
                if session is not None:
                    if inflight is not None and not inflight.done():
                        inflight.cancel()
                    release_inflight()
                    logger.info("session end: %s (발화 %d건)",
                                session.session_id, session.utterance_count)
                    sid = session.session_id
                    await registry.close(sid, msg.ended_at)
                    try:
                        summary = await storage.get_summary(sid) if storage else None
                        if summary:
                            await admin.notify_session_closed(
                                sid, summary.get("max_score") or 0,
                                bool(summary.get("interrupted")),
                            )
                    except Exception:
                        logger.exception("세션 종료 알림 실패 (session=%s)", sid)
                session = None

    except WebSocketDisconnect:
        # 연결만 끊긴 것이므로 세션은 레지스트리에 남겨 재접속 시 이어받게 한다.
        # (유휴 세션은 TTL 스위퍼가 정리한다)
        logger.info("client disconnected (session=%s)",
                    session.session_id if session else "?")
    finally:
        if inflight is not None and not inflight.done():
            inflight.cancel()
