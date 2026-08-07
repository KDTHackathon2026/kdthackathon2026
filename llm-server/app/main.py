"""보이스가드 LLM 서버 — FastAPI 앱 진입점.

실행: uvicorn app.main:app --reload --port 8400
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from .assessor import Assessor
from .config import get_settings
from .llm.factory import create_provider
from .rag.ingest import ingest_all
from .rag.retriever import Retriever
from .rag.store import VectorStore
from .ws import router as ws_router

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("voiceguard")


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    store = VectorStore(settings)
    counts = ingest_all(settings, store)  # 기동 시 지식문서 인제스트
    logger.info("RAG ingest: %s", counts)
    provider = create_provider(settings)
    logger.info("LLM provider: %s (model=%s)", provider.name, provider.model or "미정")

    app.state.settings = settings
    app.state.store = store
    app.state.retriever = Retriever(settings, store)
    app.state.provider = provider
    app.state.assessor = Assessor(settings, provider, app.state.retriever)
    yield


app = FastAPI(title="VoiceGuard LLM Server", version="0.1.0", lifespan=lifespan)
app.include_router(ws_router)


@app.get("/health")
async def health():
    s = app.state
    return {
        "status": "ok",
        "llm_provider": s.provider.name,
        "llm_model": s.provider.model or "(미정)",
        "rag_collections": {
            name: s.store.collection(name).count()
            for name in ("risk_criteria", "response_guidelines")
        },
    }


@app.post("/rag/reindex")
async def rag_reindex():
    counts = ingest_all(app.state.settings, app.state.store)
    return {"status": "ok", "chunks": counts}
