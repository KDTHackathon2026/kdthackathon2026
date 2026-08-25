"""프로토콜 확장 — 능력 협상 · 점수 선송신 · 평가 중복 억제 · 관리자 채널."""
import json

from fastapi.testclient import TestClient

from app.main import app


def _start(ws, sid, accepts=None):
    msg = {"type": "session_start", "session_id": sid, "agent_id": "counselor-01"}
    if accepts is not None:
        msg["meta"] = {"accepts": accepts}
    ws.send_json(msg)
    return ws.receive_json()


def _utter(ws, seq, text, **kw):
    ws.send_json({"type": "utterance", "seq": seq, "speaker": "customer", "text": text, **kw})


# ── 능력 협상 ────────────────────────────────────────────────────

def test_partial_not_sent_unless_requested():
    """선택 메시지를 요청하지 않은 기존 클라이언트에는 절대 보내지 않는다."""
    with TestClient(app) as client:
        with client.websocket_connect("/ws/session") as ws:
            ack = _start(ws, "feat-off")
            assert ack["enabled_features"] == []
            _utter(ws, 1, "요금 문의드립니다", local_risk={"score": 5, "level": 0})
            ws.send_json({"type": "evaluate", "request_id": "r1",
                          "utterance_seq": 1, "reason": "periodic"})
            res = ws.receive_json()
            assert res["type"] == "assessment", "첫 응답이 곧바로 assessment여야 한다"


def test_partial_sent_when_requested():
    with TestClient(app) as client:
        with client.websocket_connect("/ws/session") as ws:
            ack = _start(ws, "feat-on", accepts=["assessment_partial"])
            assert ack["enabled_features"] == ["assessment_partial"]
            _utter(ws, 1, "내가 찾아가서 가만두지 않을 거야",
                   toxicity={"is_toxic": True, "score": 0.95, "hard_categories": ["threat"]},
                   local_risk={"score": 62, "level": 2})
            ws.send_json({"type": "evaluate", "request_id": "r1",
                          "utterance_seq": 1, "reason": "hard_keyword"})

            partial = ws.receive_json()
            assert partial["type"] == "assessment_partial"
            assert partial["request_id"] == "r1"
            assert partial["risk"]["score"] > 0
            assert "guardrail" in partial
            # 스크립트는 부분 응답에 없다 — 점수만 먼저 온다
            assert "response_script" not in partial

            final = ws.receive_json()
            assert final["type"] == "assessment"
            assert final["request_id"] == "r1"
            assert final["response_script"]["lines"]


def test_unknown_feature_request_is_ignored():
    with TestClient(app) as client:
        with client.websocket_connect("/ws/session") as ws:
            ack = _start(ws, "feat-unknown", accepts=["telepathy", "assessment_partial"])
            assert ack["enabled_features"] == ["assessment_partial"]


# ── 평가 중복 억제 (single-flight) ────────────────────────────────

def test_lower_priority_trigger_is_superseded():
    """평가 진행 중 낮은 우선순위 요청이 오면 superseded로 회신하고 폐기한다."""
    with TestClient(app) as client:
        with client.websocket_connect("/ws/session") as ws:
            _start(ws, "sf-01")
            _utter(ws, 1, "내가 찾아가서 가만두지 않을 거야",
                   toxicity={"is_toxic": True, "score": 0.95, "hard_categories": ["threat"]},
                   local_risk={"score": 80, "level": 3})
            # 높은 우선순위를 먼저, 낮은 것을 곧바로 이어서 보낸다
            ws.send_json({"type": "evaluate", "request_id": "hi",
                          "utterance_seq": 1, "reason": "hard_keyword"})
            ws.send_json({"type": "evaluate", "request_id": "lo",
                          "utterance_seq": 1, "reason": "periodic"})

            seen = [ws.receive_json() for _ in range(2)]
            by_id = {m.get("request_id"): m for m in seen}
            assert by_id["lo"]["type"] == "error"
            assert by_id["lo"]["code"] == "superseded"
            assert by_id["hi"]["type"] == "assessment", "높은 우선순위 평가는 살아남아야 한다"


def test_metrics_endpoint_reports_evaluations():
    with TestClient(app) as client:
        with client.websocket_connect("/ws/session") as ws:
            _start(ws, "metrics-01")
            _utter(ws, 1, "요금이 왜 이렇게 나왔죠", local_risk={"score": 10, "level": 0})
            ws.send_json({"type": "evaluate", "request_id": "m1",
                          "utterance_seq": 1, "reason": "periodic"})
            assert ws.receive_json()["type"] == "assessment"

        body = client.get("/metrics").json()
        assert body["evaluations"] >= 1
        assert body["latency_ms"]["count"] >= 1
        assert body["prompt_version"]
        assert body["llm"]["degraded"] is False


# ── 관리자 채널 ──────────────────────────────────────────────────

def test_admin_receives_risk_alert_and_handover():
    with TestClient(app) as client:
        with client.websocket_connect("/ws/admin") as admin:
            assert admin.receive_json()["type"] == "admin_ack"

            with client.websocket_connect("/ws/session") as ws:
                _start(ws, "admin-01")
                ws.send_json({"type": "utterance", "seq": 1, "speaker": "customer",
                              "text": "내가 찾아가서 가만두지 않을 거야",
                              "toxicity": {"is_toxic": True, "score": 0.95,
                                           "hard_categories": ["threat"]},
                              "emotion": {"rms_spike": True},
                              "local_risk": {"score": 80, "level": 3}})
                ws.send_json({"type": "evaluate", "request_id": "a1",
                              "utterance_seq": 1, "reason": "hard_keyword"})
                assert ws.receive_json()["type"] == "assessment"

            alert = admin.receive_json()
            assert alert["type"] == "risk_alert"
            assert alert["session_id"] == "admin-01"
            assert alert["risk"]["level"] >= 2
            assert alert["rationale"]

            handover = admin.receive_json()
            assert handover["type"] == "handover_request"
            assert handover["reason"] == "call_interrupt"
            assert handover["suggested_opening"]


def test_admin_gets_guardrail_notice_instead_of_handover():
    """예외군 통화는 인계 요청 대신 우회 안내가 간다."""
    with TestClient(app) as client:
        with client.websocket_connect("/ws/admin") as admin:
            admin.receive_json()

            with client.websocket_connect("/ws/session") as ws:
                _start(ws, "admin-guard")
                ws.send_json({"type": "utterance", "seq": 1, "speaker": "customer",
                              "text": "아버지가 쓰러지셨어요 숨을 안 쉬어요 빨리요",
                              "toxicity": {"is_toxic": True, "score": 0.6,
                                           "hard_categories": []},
                              "emotion": {"rms_spike": True},
                              "local_risk": {"score": 95, "level": 3}})
                ws.send_json({"type": "evaluate", "request_id": "g1",
                              "utterance_seq": 1, "reason": "score_threshold"})
                res = ws.receive_json()
                assert res["risk"]["call_interrupt"] is False

            notice = admin.receive_json()
            assert notice["type"] == "guardrail_notice"
            assert notice["category"] == "emergency"
            assert notice["route_to"] == "emergency_desk"

            # 위험 단계이므로 risk_alert는 오되, handover_request는 오지 않아야 한다
            alert = admin.receive_json()
            assert alert["type"] == "risk_alert"


def test_admin_notified_on_session_close():
    with TestClient(app) as client:
        with client.websocket_connect("/ws/admin") as admin:
            admin.receive_json()
            with client.websocket_connect("/ws/session") as ws:
                _start(ws, "admin-close")
                _utter(ws, 1, "확인 부탁드립니다", local_risk={"score": 5, "level": 0})
                ws.send_json({"type": "session_end", "ended_at": "2026-09-02T14:10:00+09:00"})
                closed = admin.receive_json()
            assert closed["type"] == "session_closed"
            assert closed["session_id"] == "admin-close"
            assert closed["evidence_url"] == "/evidence/admin-close"
