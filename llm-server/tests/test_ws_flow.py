"""mock 공급자 기준 WebSocket 왕복 통합 테스트.

실행: pytest tests/ -v  (사전 인제스트 불필요 — 앱 기동 시 자동 인제스트)
"""
from fastapi.testclient import TestClient

from app.main import app


def _start_session(ws):
    ws.send_json({
        "type": "session_start",
        "session_id": "test-session-01",
        "agent_id": "counselor-01",
    })
    ack = ws.receive_json()
    assert ack["type"] == "session_ack"


def test_health():
    with TestClient(app) as client:
        r = client.get("/health")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "ok"
        # 지식문서 2종이 인제스트되어 있어야 한다
        assert body["rag_collections"]["risk_criteria"] > 0
        assert body["rag_collections"]["response_guidelines"] > 0


def test_hard_keyword_flow():
    """협박 발화 → evaluate(hard_keyword) → 위험/경고 단계 assessment."""
    with TestClient(app) as client:
        with client.websocket_connect("/ws/session") as ws:
            _start_session(ws)
            ws.send_json({
                "type": "utterance",
                "seq": 1, "speaker": "customer",
                "text": "내가 너 찾아가서 가만두지 않을 거야",
                "toxicity": {"is_toxic": True, "score": 0.95, "hard_categories": ["threat"]},
                "emotion": {"rms_spike": True},
                "local_risk": {"score": 62, "level": 2},
            })
            ws.send_json({
                "type": "evaluate",
                "request_id": "req-1", "utterance_seq": 1,
                "reason": "hard_keyword",
            })
            res = ws.receive_json()
            assert res["type"] == "assessment"
            assert res["request_id"] == "req-1"
            assert res["risk"]["level"] >= 2
            assert res["risk"]["level_name"] in ("경고", "위험")
            # 협박+유해판정+음량급증 → mock 점수 95 ≥ 기본 임계값 90 → 전화중단 플래그
            assert res["risk"]["call_interrupt"] is True
            assert res["response_script"]["lines"]
            assert res["references"], "RAG 근거가 포함되어야 한다"
            assert res["llm"]["provider"] == "mock"


def test_periodic_flow_normal():
    """평온한 발화 누적 → 정기 평가 → 낮은 단계."""
    with TestClient(app) as client:
        with client.websocket_connect("/ws/session") as ws:
            _start_session(ws)
            for i in range(1, 4):
                ws.send_json({
                    "type": "utterance",
                    "seq": i, "speaker": "customer",
                    "text": "요금 청구서 관련해서 문의드리려고요",
                    "local_risk": {"score": 3, "level": 0},
                })
            ws.send_json({
                "type": "evaluate",
                "request_id": "req-2", "utterance_seq": 3,
                "reason": "periodic",
            })
            res = ws.receive_json()
            assert res["type"] == "assessment"
            assert res["risk"]["level"] <= 1
            assert res["risk"]["call_interrupt"] is False


def test_evaluate_without_session():
    with TestClient(app) as client:
        with client.websocket_connect("/ws/session") as ws:
            ws.send_json({
                "type": "evaluate",
                "request_id": "req-x", "utterance_seq": 1,
                "reason": "manual",
            })
            res = ws.receive_json()
            assert res["type"] == "error"
            assert res["code"] == "no_session"


def test_invalid_message():
    with TestClient(app) as client:
        with client.websocket_connect("/ws/session") as ws:
            ws.send_json({"type": "unknown_type"})
            res = ws.receive_json()
            assert res["type"] == "error"
            assert res["code"] == "invalid_message"
