"""평가 오케스트레이션 — RAG 2단 검색 → LLM 추론 → assessment 조립."""
from __future__ import annotations

import json
import time

from .config import Settings
from .llm.base import LLMProvider
from .prompts import ASSESS_TEMPLATE, SYSTEM_PROMPT
from .rag.retriever import RetrievedChunk, Retriever
from .risk import clamp_score, level_for_score
from .schemas import (
    Assessment,
    EvaluateRequest,
    LLMInfo,
    RagReference,
    ResponseScript,
    RiskResult,
)
from .session import CallSession


def _chunks_text(chunks: list[RetrievedChunk]) -> str:
    if not chunks:
        return "(검색 결과 없음)"
    return "\n---\n".join(f"[{c.doc_id}] {c.text}" for c in chunks)


def _refs(chunks: list[RetrievedChunk], limit_chars: int = 160) -> list[RagReference]:
    return [
        RagReference(collection=c.collection, doc_id=c.doc_id, snippet=c.text[:limit_chars])
        for c in chunks
    ]


def _parse_llm_json(raw: str) -> dict:
    """LLM 출력에서 JSON 객체를 최대한 관대하게 추출한다."""
    raw = raw.strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        if raw.startswith("json"):
            raw = raw[4:]
    start, end = raw.find("{"), raw.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("LLM 응답에서 JSON을 찾지 못했습니다")
    return json.loads(raw[start : end + 1])


class Assessor:
    def __init__(self, settings: Settings, provider: LLMProvider, retriever: Retriever):
        self._settings = settings
        self._provider = provider
        self._retriever = retriever

    async def assess(self, session: CallSession, req: EvaluateRequest) -> Assessment:
        transcript = session.transcript_text(self._settings.context_window_utterances)
        local_score = session.latest_local_risk()

        # 1단: 위험도 판단 기준 검색 (맥락 기반)
        criteria = self._retriever.search_criteria(transcript or "일반 상담")

        # 예비 단계 추정으로 가이드라인 필터 (로컬 점수 기준 — LLM이 최종 판단)
        prelim_level = level_for_score(local_score).index
        guidelines = self._retriever.search_guidelines(transcript or "일반 상담", prelim_level)

        user_prompt = ASSESS_TEMPLATE.format(
            transcript=transcript or "(발화 없음)",
            local_risk_score=local_score,
            reason=req.reason,
            criteria_chunks=_chunks_text(criteria),
            guideline_chunks=_chunks_text(guidelines),
        )

        t0 = time.perf_counter()
        raw = await self._provider.complete_json(SYSTEM_PROMPT, user_prompt)
        latency_ms = int((time.perf_counter() - t0) * 1000)

        data = _parse_llm_json(raw)
        score = clamp_score(float(data.get("score", local_score)))
        level = level_for_score(score, prev_level=session.prev_level)
        session.prev_level = level.index

        # 최종 단계가 예비 추정과 다르면 해당 단계 가이드라인을 근거 목록에 보강
        if level.index != prelim_level:
            guidelines = self._retriever.search_guidelines(transcript or "일반 상담", level.index)

        # 확장 지점: level.index >= 2(경고)일 때 관리자 알림 webhook 발송 등

        return Assessment(
            request_id=req.request_id,
            utterance_seq=req.utterance_seq,
            risk=RiskResult(
                score=score,
                level=level.index,
                level_name=level.name,
                recommended_action=level.recommended_action,
                call_interrupt=score >= self._settings.call_interrupt_threshold,
            ),
            rationale=str(data.get("rationale", "")),
            response_script=ResponseScript(
                approach=str(data.get("approach", "")),
                lines=[str(x) for x in data.get("script_lines", [])],
            ),
            references=_refs(criteria) + _refs(guidelines),
            llm=LLMInfo(provider=self._provider.name, model=self._provider.model, latency_ms=latency_ms),
        )
