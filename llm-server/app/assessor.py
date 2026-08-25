"""평가 오케스트레이션 — RAG 3단 검색 → LLM 추론 → 가드레일 후처리 → assessment 조립.

판단 파이프라인
---------------
    evaluate 수신
      → 맥락 조립 (최근 N발화 + 로컬 판정 신호 주석)
      → RAG 검색 ① 예외 가드레일 기준 ② 위험도 판단 기준 ③ 단계별 대응 가이드라인
      → LLM 추론 (예외 판정 + 위험도 + 근거 + 스크립트)
      → 후처리 (클램프 · 히스테리시스 · 가드레일 강제 · 전화중단 플래그)
      → [점수 선송신: assessment_partial]
      → 고위험이면 자기검증 1회 → 필요 시 한 단계 하향
      → assessment 응답

가드레일과 fail-protect의 관계
-----------------------------
fail-protect("불확실하면 높은 단계")와 가드레일("예외군은 중단하지 않는다")은 방향이
반대다. 충돌하지 않도록 **적용 범위를 분리**한다.

- 보호 재생·경고 송출 → 가드레일과 무관하게 유지 (상담사 청각 보호에는 예외가 없다)
- 통화 중단·강제 라우팅 → 가드레일이 차단 (call_interrupt를 false로 강제)

즉 가드레일은 점수를 낮추지 않는다. 점수는 그대로 두고 '끊는 절차'만 막는다.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time

from .config import Settings
from .llm.base import LLMProvider
from .prompts import (
    ASSESS_TEMPLATE,
    PROMPT_VERSION,
    SYSTEM_PROMPT,
    VERIFY_SYSTEM_PROMPT,
    VERIFY_TEMPLATE,
)
from .rag.retriever import RetrievedChunk, Retriever
from .risk import LEVELS, clamp_score, level_for_score
from .schemas import (
    Assessment,
    AssessmentPartial,
    EvidenceSpan,
    EvaluateRequest,
    Guardrail,
    LLMInfo,
    RagReference,
    ResponseScript,
    RiskResult,
    SignalBreakdown,
)
from .session import CallSession

logger = logging.getLogger("voiceguard.assessor")

_VALID_CATEGORIES = {"none", "emergency", "vulnerable", "legitimate_complaint"}
_ROUTE_BY_CATEGORY = {
    "emergency": "emergency_desk",
    "vulnerable": "senior_desk",
    "legitimate_complaint": None,
    "none": None,
}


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


def _parse_guardrail(data: dict) -> Guardrail:
    """LLM의 예외 판정을 정규화한다. 값이 이상하면 '예외 아님'으로 떨어뜨린다.

    예외를 **인정하는** 쪽이 자동 중단을 막는 방향이므로, 형식 오류를 예외로 오인하면
    위험 통화가 방치될 수 있다. 따라서 파싱 실패는 보수적으로 none 처리한다.
    """
    g = data.get("guardrail")
    if not isinstance(g, dict):
        return Guardrail()

    category = str(g.get("category", "none") or "none").strip().lower()
    if category not in _VALID_CATEGORIES:
        logger.warning("알 수 없는 guardrail category=%r — none으로 처리", category)
        category = "none"

    # exempt 결정 규칙
    # - category=none        → 예외 아님
    # - exempt를 명시적으로 false로 준 경우 → **모델의 거부를 존중한다.**
    #   시스템 프롬프트는 "명시적 성희롱·신체 위협은 어떤 사정이 있어도 예외가 아니다"라고
    #   지시하므로, 모델이 category를 달면서 exempt=false를 주는 것은 정당한 판단이다.
    #   이걸 덮어쓰면 협박 통화가 예외로 빠져 관리자 인계가 통째로 사라진다.
    # - exempt가 누락된 경우  → 예외로 인정 (예외 누락의 비용이 오적용보다 크다)
    raw_exempt = g.get("exempt", None)
    if category == "none":
        exempt = False
    elif raw_exempt is False:
        exempt = False
        logger.info("모델이 %s 범주를 달았으나 exempt=false로 거부 — 예외 적용하지 않음", category)
    else:
        exempt = True

    route = g.get("route_to")
    route = None if route in (None, "", "null") else str(route)
    if route is None:
        route = _ROUTE_BY_CATEGORY.get(category)
    if not exempt:
        route = None      # 예외가 아니면 우회 대상도 없다

    return Guardrail(
        exempt=exempt,
        category=category,  # type: ignore[arg-type]
        reason=str(g.get("reason", "") or "")[:300],
        route_to=route,
    )


def _parse_evidence(data: dict, limit: int = 3) -> list[EvidenceSpan]:
    out: list[EvidenceSpan] = []
    for item in (data.get("evidence_spans") or [])[:limit]:
        if not isinstance(item, dict):
            continue
        try:
            out.append(EvidenceSpan(
                seq=int(item.get("seq", 0)),
                quote=str(item.get("quote", ""))[:200],
                weight=max(0.0, min(1.0, float(item.get("weight", 0.0) or 0.0))),
                tag=str(item.get("tag", ""))[:40],
            ))
        except (TypeError, ValueError):
            continue
    return out


def _parse_breakdown(data: dict) -> SignalBreakdown:
    b = data.get("signal_breakdown")
    if not isinstance(b, dict):
        return SignalBreakdown()
    try:
        vals = {k: max(0, int(b.get(k, 0) or 0)) for k in ("language", "acoustic", "context")}
    except (TypeError, ValueError):
        return SignalBreakdown()
    total = sum(vals.values())
    if total == 0:
        return SignalBreakdown()
    if total != 100:  # 합이 100이 아니면 정규화한다
        vals = {k: round(v * 100 / total) for k, v in vals.items()}
        drift = 100 - sum(vals.values())
        vals["language"] += drift
    return SignalBreakdown(**vals)


class Assessor:
    def __init__(self, settings: Settings, provider: LLMProvider, retriever: Retriever):
        self._settings = settings
        self._provider = provider
        self._retriever = retriever

    async def assess(
        self,
        session: CallSession,
        req: EvaluateRequest,
        on_partial=None,
    ) -> Assessment:
        """심층 평가 1건.

        on_partial: 점수 확정 직후 호출되는 async 콜백(AssessmentPartial 1개를 받는다).
        스크립트 조립·자기검증을 기다리지 않고 대시보드를 먼저 갱신하기 위한 경로다.
        """
        transcript = session.transcript_text(self._settings.context_window_utterances)
        query = transcript or "일반 상담"
        local_score = session.latest_local_risk()

        # RAG — 예외 기준 / 판단 기준 / 대응 가이드라인
        # Chroma 질의는 동기 함수다. 그대로 await 없이 부르면 검색이 끝날 때까지
        # 이벤트 루프 전체가 멈춰 다른 세션의 응답 전송·관리자 push까지 지연된다.
        # 이 코드베이스의 다른 I/O(스토리지)와 마찬가지로 스레드로 넘긴다.
        prelim_level = level_for_score(local_score).index  # 예비 단계(LLM 호출 전 추정)
        exceptions, criteria, guidelines = await asyncio.gather(
            asyncio.to_thread(self._retriever.search_exceptions, query),
            asyncio.to_thread(self._retriever.search_criteria, query),
            asyncio.to_thread(self._retriever.search_guidelines, query, prelim_level),
        )

        user_prompt = ASSESS_TEMPLATE.format(
            transcript=transcript or "(발화 없음)",
            local_risk_score=local_score,
            reason=req.reason,
            exception_chunks=_chunks_text(exceptions),
            criteria_chunks=_chunks_text(criteria),
            guideline_chunks=_chunks_text(guidelines),
        )

        t0 = time.perf_counter()
        raw = await self._provider.complete_json(SYSTEM_PROMPT, user_prompt)
        latency_ms = int((time.perf_counter() - t0) * 1000)   # 자기검증 시 아래에서 누적

        data = _parse_llm_json(raw)
        guardrail = _parse_guardrail(data)
        score = clamp_score(float(data.get("score", local_score)))
        level = level_for_score(score, prev_level=session.prev_level)

        risk = self._build_risk(score, level, guardrail)

        # 점수 선송신 — 스크립트·자기검증을 기다리지 않고 대시보드를 먼저 움직인다.
        # 뒤이은 자기검증이 하향시키면 최종 점수가 이 값보다 낮을 수 있으나, 방향이
        # '높게 먼저 → 낮게 정정'이므로 fail-protect와 어긋나지 않는다.
        if on_partial is not None and self._settings.partial_assessment:
            await on_partial(AssessmentPartial(
                request_id=req.request_id, utterance_seq=req.utterance_seq,
                risk=risk, guardrail=guardrail,
            ))

        # 고위험 자기검증 — 오탐 비용이 큰 구간에서만 짧은 2차 확인
        verdict: str | None = None
        threshold = self._settings.verify_threshold
        if threshold and score >= threshold:
            t1 = time.perf_counter()
            verdict, score, level = await self._verify(
                transcript, score, level, str(data.get("rationale", "")), session.prev_level
            )
            # 클라이언트가 실제로 기다린 시간이 지표가 되어야 하므로 검증 호출도 누적한다
            latency_ms += int((time.perf_counter() - t1) * 1000)
            risk = self._build_risk(score, level, guardrail)

        session.prev_level = level.index

        # 최종 단계가 예비 추정과 다르면 그 단계 가이드라인으로 근거를 교체
        if level.index != prelim_level:
            guidelines = await asyncio.to_thread(
                self._retriever.search_guidelines, query, level.index)

        return Assessment(
            request_id=req.request_id,
            utterance_seq=req.utterance_seq,
            risk=risk,
            guardrail=guardrail,
            rationale=str(data.get("rationale", "")),
            response_script=ResponseScript(
                approach=str(data.get("approach", "")),
                lines=[str(x) for x in data.get("script_lines", [])],
            ),
            evidence_spans=_parse_evidence(data),
            signal_breakdown=_parse_breakdown(data),
            references=_refs(exceptions) + _refs(criteria) + _refs(guidelines),
            llm=LLMInfo(
                provider=self._provider.name,
                model=self._provider.model,
                latency_ms=latency_ms,
                prompt_version=PROMPT_VERSION,
                verification=verdict,
            ),
        )

    def _build_risk(self, score: int, level, guardrail: Guardrail) -> RiskResult:
        """전화중단 플래그 산정 — 가드레일이 최종 결정권을 가진다."""
        interrupt = score >= self._settings.call_interrupt_threshold
        if guardrail.exempt and interrupt:
            logger.info(
                "가드레일 적용 — 점수 %d(중단 임계 %d) 이나 예외군(%s)이므로 전화중단을 억제",
                score, self._settings.call_interrupt_threshold, guardrail.category,
            )
            interrupt = False
        return RiskResult(
            score=score, level=level.index, level_name=level.name,
            recommended_action=level.recommended_action, call_interrupt=interrupt,
        )

    async def _verify(self, transcript: str, score: int, level, rationale: str,
                      prev_level: int) -> tuple[str, int, object]:
        """고위험 판정 1건에 대한 자기검증. 실패하면 원 판정을 유지한다."""
        try:
            raw = await self._provider.complete_json(
                VERIFY_SYSTEM_PROMPT,
                VERIFY_TEMPLATE.format(
                    transcript=transcript or "(발화 없음)",
                    score=score, level_name=level.name, rationale=rationale or "(없음)",
                ),
            )
            verdict = str(_parse_llm_json(raw).get("verdict", "uphold")).strip().lower()
        except Exception:
            logger.exception("자기검증 실패 — 1차 판정을 유지합니다")
            return "uphold", score, level

        if verdict != "downgrade":
            return "uphold", score, level

        # 한 단계만 내린다. 새 점수는 내려간 단계 구간의 상단으로 둔다.
        #
        # 여기서는 level_for_score의 히스테리시스를 타지 않고 목표 단계를 직접 쓴다.
        # 히스테리시스는 "짧은 판정 흔들림"을 흡수하는 장치이지, 검증이 내린 명시적
        # 하향 결정까지 되돌리라는 규칙이 아니다. 그대로 태우면 점수만 74로 내려가고
        # 단계는 '위험'으로 남아 `74점 · 위험`이라는 모순된 쌍이 클라이언트와 증거
        # 패키지에 그대로 실린다.
        target = max(0, level.index - 1)
        new_level = LEVELS[target]
        new_score = max(new_level.min_score, LEVELS[level.index].min_score - 1)
        logger.info("자기검증 하향: %d점(%s) → %d점(%s)",
                    score, level.name, new_score, new_level.name)
        return "downgrade", new_score, new_level
