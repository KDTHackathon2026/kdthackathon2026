"""WebSocket 메시지 계약 — 설계문서 4절과 1:1 대응하는 Pydantic 모델."""
from __future__ import annotations

from typing import Annotated, Literal, Union

from pydantic import BaseModel, Field

# ── 클라이언트 → 서버 ──────────────────────────────────────────


class SessionStart(BaseModel):
    type: Literal["session_start"]
    session_id: str
    agent_id: str = ""
    started_at: str = ""
    meta: dict = Field(default_factory=dict)


class Toxicity(BaseModel):
    is_toxic: bool = False
    score: float = 0.0
    hard_categories: list[str] = Field(default_factory=list)  # threat | harass ...


class Emotion(BaseModel):
    rms_spike: bool | None = None
    pitch_trend: str | None = None          # rising | falling | flat
    speech_rate_sps: float | None = None    # 음절/초
    interruption: bool | None = None
    arousal: float | None = None            # 0~1


class LocalRisk(BaseModel):
    score: float = 0.0   # 클라이언트 위험도 엔진 누적값 (0~100)
    level: int = 0       # 0 정상 / 1 주의 / 2 경고 / 3 위험


class Utterance(BaseModel):
    type: Literal["utterance"]
    seq: int
    speaker: Literal["customer", "agent"]
    text: str
    started_at_ms: int = 0
    ended_at_ms: int = 0
    toxicity: Toxicity = Field(default_factory=Toxicity)
    emotion: Emotion = Field(default_factory=Emotion)
    local_risk: LocalRisk = Field(default_factory=LocalRisk)


TriggerReason = Literal["hard_keyword", "score_threshold", "periodic", "manual"]


class EvaluateRequest(BaseModel):
    type: Literal["evaluate"]
    request_id: str
    utterance_seq: int
    reason: TriggerReason


class SessionEnd(BaseModel):
    type: Literal["session_end"]
    ended_at: str = ""


ClientMessage = Annotated[
    Union[SessionStart, Utterance, EvaluateRequest, SessionEnd],
    Field(discriminator="type"),
]


class ClientEnvelope(BaseModel):
    """수신 JSON을 type 판별자로 파싱하기 위한 래퍼."""
    root: ClientMessage


# ── 서버 → 클라이언트 ──────────────────────────────────────────


class SessionAck(BaseModel):
    type: Literal["session_ack"] = "session_ack"
    session_id: str
    # 서버가 이미 보유한 발화 수. 0이면 새 세션, >0이면 이전 맥락을 이어받은 것.
    # (선택 필드 — 모르는 클라이언트는 무시하면 된다. 정의서 6절 전방 호환)
    restored_utterances: int = 0
    # 이 세션에서 서버가 실제로 보낼 선택적 메시지 타입.
    # 클라이언트가 session_start.meta.accepts로 요청한 것 중 서버가 지원하는 것만 담긴다.
    # 빈 배열이면 기존 3종(session_ack/assessment/error)만 오간다.
    enabled_features: list[str] = Field(default_factory=list)


GuardrailCategory = Literal[
    "none",                  # 예외 아님 — 통상 위험도 판단을 따른다
    "emergency",             # 생명·건강·긴급 민원
    "vulnerable",            # 취약계층(고령·장애·언어 불편·대리 민원)
    "legitimate_complaint",  # 표현이 거칠어도 기관·제도를 향한 정당한 항의
]


class Guardrail(BaseModel):
    """예외 가드레일 판정 (기획서 「예외 가드레일」 항목).

    exempt=true면 위험도 점수와 무관하게 프로토콜 실행(통화 중단·강제 라우팅)을 하지 않는다.
    단, 상담사 청각 보호(보호 재생)와 경고 송출은 그대로 유지된다 —
    가드레일이 차단하는 것은 '통화를 끊는 자동 절차'이지 '상담사를 보호하는 조치'가 아니다.
    """
    exempt: bool = False
    category: GuardrailCategory = "none"
    reason: str = ""
    route_to: str | None = None   # emergency_desk | senior_desk | null


class EvidenceSpan(BaseModel):
    """판단에 기여한 발화 근거 — UI 대시보드 하이라이트용.

    weight는 정량 어트리뷰션이 아니라 **모델이 스스로 밝힌 기여도**다. UI 표기 시에도
    그렇게 라벨링할 것.
    """
    seq: int
    quote: str
    weight: float = 0.0     # 0.0~1.0
    tag: str = ""           # threat | harass | intimidation | insult | escalation ...


class SignalBreakdown(BaseModel):
    """위험 판단에 기여한 신호 유형별 비중(합 100). 모델 자기보고값."""
    language: int = 0   # 발화 내용(언어)
    acoustic: int = 0   # 음향 신호(음량·속도·끼어들기)
    context: int = 0    # 누적 맥락(반복·상승 추세)


class RiskResult(BaseModel):
    score: int                 # 0~100
    level: int                 # 0~3
    level_name: str            # 정상/주의/경고/위험
    recommended_action: str
    call_interrupt: bool = False  # score >= CALL_INTERRUPT_THRESHOLD 시 전화중단 플래그


class ResponseScript(BaseModel):
    approach: str
    lines: list[str] = Field(default_factory=list)


class RagReference(BaseModel):
    collection: str
    doc_id: str
    snippet: str


class LLMInfo(BaseModel):
    provider: str
    model: str
    latency_ms: int
    # 판정에 사용된 프롬프트 버전 — 평가셋 결과와 대조해 프롬프트 변경의 영향을 추적한다
    prompt_version: str = ""
    # 고위험 판정 시 수행한 자기검증 결과: uphold | downgrade | (미수행 시 None)
    verification: str | None = None


class Assessment(BaseModel):
    type: Literal["assessment"] = "assessment"
    request_id: str
    utterance_seq: int
    risk: RiskResult
    guardrail: Guardrail = Field(default_factory=Guardrail)
    rationale: str
    response_script: ResponseScript
    evidence_spans: list[EvidenceSpan] = Field(default_factory=list)
    signal_breakdown: SignalBreakdown = Field(default_factory=SignalBreakdown)
    references: list[RagReference] = Field(default_factory=list)
    llm: LLMInfo


class AssessmentPartial(BaseModel):
    """1차 응답 — 점수·단계만 먼저 보낸다 (체감 지연 제거).

    스크립트 생성은 출력 토큰의 대부분을 차지하지만 UI가 즉시 필요한 것은 점수다.
    클라이언트는 이 메시지로 대시보드 숫자를 먼저 갱신하고, 뒤이어 도착하는
    `assessment`로 스크립트 영역을 채운다.
    모르는 클라이언트는 무시하면 된다(정의서 6절 전방 호환).
    """
    type: Literal["assessment_partial"] = "assessment_partial"
    request_id: str
    utterance_seq: int
    risk: RiskResult
    guardrail: Guardrail = Field(default_factory=Guardrail)


class ErrorMessage(BaseModel):
    type: Literal["error"] = "error"
    request_id: str | None = None
    code: str
    message: str
