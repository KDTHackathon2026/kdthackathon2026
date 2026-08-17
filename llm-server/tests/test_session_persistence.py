"""세션 누적·복원·기록 테스트.

한 통화(=하나의 session_id)가 연결이 끊기거나 서버가 재시작돼도 맥락을 이어
판단할 수 있어야 하고, 통화 종료 후에도 기록이 남아야 한다.
"""
from fastapi.testclient import TestClient

from app.main import app


def _utt(seq, text, speaker="customer", score=10, level=0):
    return {
        "type": "utterance", "seq": seq, "speaker": speaker, "text": text,
        "local_risk": {"score": score, "level": level},
    }


def _start(ws, session_id, agent_id="counselor-01"):
    ws.send_json({"type": "session_start", "session_id": session_id, "agent_id": agent_id})
    ack = ws.receive_json()
    assert ack["type"] == "session_ack"
    return ack


def _flush(ws):
    """앞서 보낸 메시지가 모두 처리됐음을 보장하는 동기화 지점.

    utterance/session_end는 응답이 없어서, 보내자마자 소켓을 닫으면 서버가
    처리하기 전에 연결이 끊길 수 있다. 서버는 메시지를 순서대로 처리하므로
    알 수 없는 타입을 하나 보내고 그 error 응답을 받으면 앞선 것들은 모두 끝난 상태다.
    """
    ws.send_json({"type": "__sync__"})
    res = ws.receive_json()
    assert res["type"] == "error" and res["code"] == "invalid_message"


def test_context_accumulates_within_session():
    """발화가 누적되어 평가 시 전사 전체가 LLM에 전달된다."""
    with TestClient(app) as client:
        with client.websocket_connect("/ws/session") as ws:
            _start(ws, "acc-001")
            ws.send_json(_utt(1, "환불이 왜 이렇게 늦어요?"))
            ws.send_json(_utt(2, "확인해 드리겠습니다", speaker="agent"))
            ws.send_json(_utt(3, "벌써 2주째잖아요"))
            ws.send_json({"type": "evaluate", "request_id": "r1",
                          "utterance_seq": 3, "reason": "periodic"})
            assert ws.receive_json()["type"] == "assessment"

        detail = client.get("/sessions/acc-001").json()
        assert [u["seq"] for u in detail["utterances"]] == [1, 2, 3]
        assert detail["session"]["utterance_count"] == 3
        assert len(detail["assessments"]) == 1


def test_resume_after_reconnect_keeps_context():
    """연결이 끊겼다 같은 session_id로 재접속하면 맥락을 이어받는다."""
    with TestClient(app) as client:
        with client.websocket_connect("/ws/session") as ws:
            ack = _start(ws, "resume-001")
            assert ack["restored_utterances"] == 0      # 새 세션
            ws.send_json(_utt(1, "요금이 이상하게 나왔어요"))
            ws.send_json(_utt(2, "지난달보다 두 배예요"))
            _flush(ws)

        # 재접속 — 서버가 이전 맥락을 보유하고 있어야 한다
        with client.websocket_connect("/ws/session") as ws:
            ack = _start(ws, "resume-001")
            assert ack["restored_utterances"] == 2, "재접속 시 이전 발화를 이어받아야 한다"
            ws.send_json(_utt(3, "설명 좀 해주세요"))
            ws.send_json({"type": "evaluate", "request_id": "r2",
                          "utterance_seq": 3, "reason": "periodic"})
            assert ws.receive_json()["type"] == "assessment"

        detail = client.get("/sessions/resume-001").json()
        assert [u["seq"] for u in detail["utterances"]] == [1, 2, 3]


def test_replayed_utterances_are_idempotent():
    """클라이언트가 재연결하며 최근 발화를 재전송해도 전사가 중복되지 않는다."""
    with TestClient(app) as client:
        with client.websocket_connect("/ws/session") as ws:
            _start(ws, "dedup-001")
            for seq in (1, 2, 3):
                ws.send_json(_utt(seq, f"발화 {seq}"))
            _flush(ws)

        with client.websocket_connect("/ws/session") as ws:
            _start(ws, "dedup-001")
            for seq in (1, 2, 3):                       # 그대로 재전송
                ws.send_json(_utt(seq, f"발화 {seq}"))
            ws.send_json(_utt(2, "발화 2 (수정본)"))     # 같은 seq 갱신
            ws.send_json({"type": "evaluate", "request_id": "r3",
                          "utterance_seq": 3, "reason": "manual"})
            assert ws.receive_json()["type"] == "assessment"

        detail = client.get("/sessions/dedup-001").json()
        seqs = [u["seq"] for u in detail["utterances"]]
        assert seqs == [1, 2, 3], f"중복이 생겼습니다: {seqs}"
        assert detail["utterances"][1]["text"] == "발화 2 (수정본)"


def test_context_survives_server_restart():
    """프로세스가 재시작돼도 DB에서 맥락을 복원한다 (TestClient 재진입 = 재기동)."""
    with TestClient(app) as client:
        with client.websocket_connect("/ws/session") as ws:
            _start(ws, "restart-001")
            ws.send_json(_utt(1, "배송이 안 왔어요"))
            ws.send_json(_utt(2, "일주일이 지났습니다"))
            _flush(ws)

    # 여기서 lifespan 종료 → 레지스트리(메모리) 소멸, DB만 남음
    with TestClient(app) as client:
        with client.websocket_connect("/ws/session") as ws:
            ack = _start(ws, "restart-001")
            assert ack["restored_utterances"] == 2, "재기동 후 DB에서 맥락을 복원해야 한다"


def test_session_end_marks_record_and_history_lists_it():
    with TestClient(app) as client:
        with client.websocket_connect("/ws/session") as ws:
            _start(ws, "end-001")
            ws.send_json(_utt(1, "문의 감사합니다", speaker="agent"))
            ws.send_json({"type": "session_end", "ended_at": "2026-08-17T10:00:00+09:00"})
            _flush(ws)

        detail = client.get("/sessions/end-001").json()
        assert detail["session"]["ended_at"]

        listed = client.get("/sessions").json()["sessions"]
        assert any(s["session_id"] == "end-001" for s in listed)


def test_get_unknown_session_404():
    with TestClient(app) as client:
        assert client.get("/sessions/does-not-exist").status_code == 404
