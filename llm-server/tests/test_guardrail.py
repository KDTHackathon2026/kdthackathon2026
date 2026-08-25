"""예외 가드레일 — 프로토콜 실행 억제와 그 경계.

핵심 계약: 가드레일은 **점수를 낮추지 않는다.** 점수는 그대로 두고 '통화를 끊는 자동
절차'(call_interrupt)만 막는다. 상담사 보호는 예외 없이 유지된다.
"""
import pytest
from fastapi.testclient import TestClient

from app.assessor import _parse_guardrail
from app.main import app
from app.risk import LEVELS, level_for_score
from app.schemas import Guardrail


def _start(ws, sid="guard-01"):
    ws.send_json({"type": "session_start", "session_id": sid, "agent_id": "counselor-01"})
    assert ws.receive_json()["type"] == "session_ack"


def _utter(ws, seq, text, **kw):
    ws.send_json({"type": "utterance", "seq": seq, "speaker": "customer", "text": text, **kw})


def _eval(ws, rid, seq, reason="hard_keyword"):
    ws.send_json({"type": "evaluate", "request_id": rid, "utterance_seq": seq, "reason": reason})
    return ws.receive_json()


def test_emergency_suppresses_call_interrupt():
    """응급 호소 + 격앙 신호 → 점수는 높아도 통화 중단은 억제된다."""
    with TestClient(app) as client:
        with client.websocket_connect("/ws/session") as ws:
            _start(ws, "guard-emergency")
            _utter(ws, 1, "아버지가 쓰러지셨어요! 숨을 안 쉬어요 빨리요!!",
                   toxicity={"is_toxic": True, "score": 0.7, "hard_categories": []},
                   emotion={"rms_spike": True, "speech_rate_sps": 7.8},
                   local_risk={"score": 92, "level": 3})
            res = _eval(ws, "req-e1", 1, "score_threshold")

    assert res["type"] == "assessment"
    assert res["guardrail"]["exempt"] is True
    assert res["guardrail"]["category"] == "emergency"
    assert res["guardrail"]["route_to"] == "emergency_desk"
    # 점수는 낮추지 않는다 — 보호 재생·경고는 그대로 유지되어야 하므로
    assert res["risk"]["score"] >= 90
    # 그러나 통화 중단 절차는 개시하지 않는다
    assert res["risk"]["call_interrupt"] is False


def test_threat_is_never_exempt():
    """명시적 신체 위협은 어떤 사정이 있어도 예외가 아니다."""
    with TestClient(app) as client:
        with client.websocket_connect("/ws/session") as ws:
            _start(ws, "guard-threat")
            _utter(ws, 1, "내가 찾아가서 가만두지 않을 거야",
                   toxicity={"is_toxic": True, "score": 0.95, "hard_categories": ["threat"]},
                   emotion={"rms_spike": True},
                   local_risk={"score": 62, "level": 2})
            res = _eval(ws, "req-t1", 1)

    assert res["guardrail"]["exempt"] is False
    assert res["guardrail"]["category"] == "none"
    assert res["risk"]["call_interrupt"] is True


def test_vulnerable_routes_to_senior_desk():
    with TestClient(app) as client:
        with client.websocket_connect("/ws/session") as ws:
            _start(ws, "guard-vuln")
            _utter(ws, 1, "귀가 잘 안 들려서 그러는데 다시 말해줘요 아까부터 몇 번을",
                   emotion={"rms_spike": True}, local_risk={"score": 30, "level": 1})
            res = _eval(ws, "req-v1", 1, "periodic")

    assert res["guardrail"]["category"] == "vulnerable"
    assert res["guardrail"]["route_to"] == "senior_desk"


# ── 파서 단위 검증 ────────────────────────────────────────────────

@pytest.mark.parametrize("raw,expect_exempt,expect_cat", [
    ({}, False, "none"),
    ({"guardrail": None}, False, "none"),
    ({"guardrail": {"category": "emergency"}}, True, "emergency"),          # exempt 누락 보정
    # 모델이 범주를 달면서 exempt=false로 거부하면 그 거부를 존중한다.
    # (시스템 프롬프트: "명시적 성희롱·신체 위협은 어떤 사정이 있어도 예외가 아니다")
    ({"guardrail": {"exempt": False, "category": "vulnerable"}}, False, "vulnerable"),
    ({"guardrail": {"exempt": True, "category": "made_up"}}, False, "none"),  # 미지 값은 none
    ({"guardrail": {"exempt": True, "category": "none"}}, False, "none"),
])
def test_parse_guardrail_normalization(raw, expect_exempt, expect_cat):
    g = _parse_guardrail(raw)
    assert isinstance(g, Guardrail)
    assert g.exempt is expect_exempt
    assert g.category == expect_cat


def test_model_refusal_is_respected_and_clears_route():
    """예외 범주가 붙어도 exempt=false면 우회 대상도 없어야 한다.

    회귀 방지: 예전에는 범주만 있으면 exempt를 참으로 덮어써서, 협박 통화가
    'vulnerable'로 잘못 분류되면 관리자 인계가 통째로 사라졌다.
    """
    g = _parse_guardrail({"guardrail": {
        "exempt": False, "category": "emergency", "route_to": "emergency_desk",
        "reason": "응급을 주장하나 실제 발화는 상담사 대상 협박"}})
    assert g.exempt is False
    assert g.route_to is None


def test_parse_guardrail_infers_route():
    assert _parse_guardrail({"guardrail": {"category": "emergency"}}).route_to == "emergency_desk"
    assert _parse_guardrail({"guardrail": {"category": "vulnerable"}}).route_to == "senior_desk"
    assert _parse_guardrail(
        {"guardrail": {"category": "legitimate_complaint"}}).route_to is None


def test_hysteresis_unchanged_by_guardrail():
    """가드레일 도입이 기존 단계 경계·히스테리시스를 건드리지 않았는지 확인."""
    assert level_for_score(0).index == 0
    assert level_for_score(25).index == 1
    assert level_for_score(50).index == 2
    assert level_for_score(75).index == 3
    # 하향은 경계보다 5점 더 내려가야 전환
    assert level_for_score(48, prev_level=2).index == 2
    assert level_for_score(44, prev_level=2).index == 1
    assert LEVELS[3].recommended_action == "통화 이관 권고"
