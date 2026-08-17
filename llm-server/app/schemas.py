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


class Assessment(BaseModel):
    type: Literal["assessment"] = "assessment"
    request_id: str
    utterance_seq: int
    risk: RiskResult
    rationale: str
    response_script: ResponseScript
    references: list[RagReference] = Field(default_factory=list)
    llm: LLMInfo


class ErrorMessage(BaseModel):
    type: Literal["error"] = "error"
    request_id: str | None = None
    code: str
    message: str
