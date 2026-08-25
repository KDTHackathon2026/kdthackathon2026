"""보이스가드 LLM 서버 — FastAPI 앱 진입점.

실행: uvicorn app.main:app --reload --port 8400
"""
from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse

from .admin import AdminHub
from .assessor import Assessor
from .config import get_settings
from .evidence import build_package, render_html
from .llm.factory import create_provider
from .llm.resilient import ResilientProvider
from .metrics import Metrics
from .rag.ingest import ingest_all
from .rag.retriever import Retriever
from .rag.store import VectorStore
from .session import SessionRegistry
from .storage import Storage
from .prompts import PROMPT_VERSION
from .ws import router as ws_router

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("voiceguard")

SWEEP_INTERVAL_SEC = 60


async def _sweeper(registry: SessionRegistry):
    """유휴 세션을 주기적으로 메모리에서 내린다 (DB 기록은 남는다)."""
    while True:
        try:
            await asyncio.sleep(SWEEP_INTERVAL_SEC)
            registry.sweep()
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("세션 스위퍼 오류")


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    store = VectorStore(settings)
    counts = ingest_all(settings, store)  # 기동 시 지식문서 인제스트
    logger.info("RAG ingest: %s", counts)
    # 장애 격리 래퍼로 감싼다 — 타임아웃·재시도·서킷 브레이커 + mock 자동 강등.
    # 실제 공급자가 죽어도 assessment는 계속 나가므로 시연 중 화면이 멈추지 않는다.
    inner = create_provider(settings)
    provider = ResilientProvider(
        inner,
        timeout_sec=settings.llm_timeout_sec,
        retries=settings.llm_retries,
        failure_threshold=settings.llm_failure_threshold,
        recovery_sec=settings.llm_recovery_sec,
    )
    logger.info("LLM provider: %s (model=%s, timeout=%.1fs, retries=%d)",
                inner.name, inner.model or "미정",
                settings.llm_timeout_sec, settings.llm_retries)

    storage: Storage | None = None
    if settings.db_path:
        try:
            storage = Storage(settings.db_path)
            logger.info("통화 기록 DB: %s", settings.db_path)
        except Exception:
            # 저장은 보조 경로다. 실패해도 서버는 메모리만으로 계속 동작한다.
            logger.exception("통화 기록 DB 초기화 실패 — 메모리 전용으로 계속합니다")
            storage = None
    else:
        logger.info("통화 기록 DB 비활성 (DB_PATH 미설정) — 맥락은 메모리에만 유지")

    registry = SessionRegistry(
        storage,
        context_window=settings.context_window_utterances,
        max_utterances=settings.session_max_utterances,
        ttl_sec=settings.session_ttl_min * 60,
    )

    app.state.settings = settings
    app.state.store = store
    app.state.retriever = Retriever(settings, store)
    app.state.provider = provider
    app.state.assessor = Assessor(settings, provider, app.state.retriever)
    app.state.storage = storage
    app.state.registry = registry
    app.state.admin = AdminHub()
    app.state.metrics = Metrics()

    sweeper = asyncio.create_task(_sweeper(registry))
    try:
        yield
    finally:
        sweeper.cancel()
        try:
            await sweeper
        except asyncio.CancelledError:
            pass
        # 자체 HTTP 커넥션을 여는 공급자(grok 등)는 정리한다
        closer = getattr(provider, "aclose", None)
        if closer is not None:
            try:
                await closer()
            except Exception:
                logger.exception("LLM 공급자 정리 실패")
        if storage is not None:
            storage.close()


app = FastAPI(title="VoiceGuard LLM Server", version="0.3.0", lifespan=lifespan)
app.include_router(ws_router)


@app.get("/health")
async def health():
    s = app.state
    return {
        # 강등 중이면 degraded — 판정 품질이 떨어진 상태임을 숨기지 않는다
        "status": "degraded" if s.provider.is_open else "ok",
        "llm_provider": s.provider.name,
        "llm_model": s.provider.model or "(미정)",
        "llm": s.provider.status(),
        "prompt_version": PROMPT_VERSION,
        "rag_collections": {
            name: s.store.collection(name).count()
            for name in ("risk_criteria", "response_guidelines", "exception_rules")
        },
        "live_sessions": s.registry.live_count,
        "admin_subscribers": s.admin.client_count,
        "storage": s.settings.db_path if s.storage is not None else None,
    }


@app.get("/metrics")
async def metrics():
    """리허설 단위 지표 — 발표에 쓸 p50/p95 지연과 판정 분포."""
    s = app.state
    return {
        **s.metrics.snapshot(),
        "llm": s.provider.status(),
        "prompt_version": PROMPT_VERSION,
        "admin_subscribers": s.admin.client_count,
        "live_sessions": s.registry.live_count,
    }


@app.post("/rag/reindex")
async def rag_reindex():
    counts = ingest_all(app.state.settings, app.state.store)
    return {"status": "ok", "chunks": counts}


# ── 통화 기록 조회 (사후 분석·관리자 대시보드용) ─────────────────


@app.get("/sessions")
async def list_sessions(limit: int = 50):
    if app.state.storage is None:
        raise HTTPException(503, "통화 기록 저장이 비활성화되어 있습니다 (DB_PATH 미설정)")
    return {"sessions": await app.state.storage.list_sessions(limit)}


@app.get("/sessions/{session_id}")
async def get_session(session_id: str):
    if app.state.storage is None:
        raise HTTPException(503, "통화 기록 저장이 비활성화되어 있습니다 (DB_PATH 미설정)")
    data = await app.state.storage.get_session(session_id)
    if data is None:
        raise HTTPException(404, f"세션을 찾을 수 없습니다: {session_id}")
    return data


# ── 증거 패키지 (산안법 41조 이행 증빙) ──────────────────────────


async def _evidence_package(session_id: str) -> dict:
    if app.state.storage is None:
        raise HTTPException(503, "통화 기록 저장이 비활성화되어 있습니다 (DB_PATH 미설정)")
    record = await app.state.storage.get_session(session_id)
    if record is None:
        raise HTTPException(404, f"세션을 찾을 수 없습니다: {session_id}")
    return build_package(record)


# .html 경로를 먼저 선언한다 — FastAPI는 선언 순서로 매칭하므로, JSON 경로가 앞에 있으면
# /evidence/abc.html이 session_id="abc.html"로 잡혀 404가 난다.
@app.get("/evidence/{session_id}.html", response_class=HTMLResponse)
async def evidence_html(session_id: str):
    """인쇄 가능한 한 장짜리 리포트 — 관리자 화면에서 바로 열어 제출·보관한다."""
    return HTMLResponse(render_html(await _evidence_package(session_id)))


@app.get("/evidence/{session_id}")
async def evidence_json(session_id: str):
    return await _evidence_package(session_id)
