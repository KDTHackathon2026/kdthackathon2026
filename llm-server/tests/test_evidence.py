"""증거 패키지 — 조립 · 마스킹 · 해시 안정성 · 리포트 렌더."""
import json
import re

from fastapi.testclient import TestClient

from app.evidence import build_package, render_html
from app.main import app
from app.masking import mask_pii


def _run_call(client, sid: str):
    with client.websocket_connect("/ws/session") as ws:
        ws.send_json({"type": "session_start", "session_id": sid, "agent_id": "counselor-07"})
        ws.receive_json()
        ws.send_json({"type": "utterance", "seq": 1, "speaker": "customer",
                      "text": "제 번호는 010-1234-5678이고 계좌는 110-234-567890이에요",
                      "local_risk": {"score": 8, "level": 0}})
        ws.send_json({"type": "utterance", "seq": 2, "speaker": "customer",
                      "text": "내가 찾아가서 가만두지 않을 거야",
                      "toxicity": {"is_toxic": True, "score": 0.95,
                                   "hard_categories": ["threat"]},
                      "emotion": {"rms_spike": True},
                      "local_risk": {"score": 80, "level": 3}})
        ws.send_json({"type": "evaluate", "request_id": "e1",
                      "utterance_seq": 2, "reason": "hard_keyword"})
        res = ws.receive_json()
        assert res["type"] == "assessment"
        ws.send_json({"type": "session_end", "ended_at": "2026-09-02T14:12:00+09:00"})
    return res


def test_evidence_package_shape_and_masking():
    with TestClient(app) as client:
        _run_call(client, "ev-01")
        pkg = client.get("/evidence/ev-01").json()

    assert pkg["session_id"] == "ev-01"
    assert pkg["agent_id"] == "counselor-07"
    assert pkg["utterance_count"] == 2
    assert pkg["assessment_count"] == 1
    assert pkg["peak_risk"]["score"] >= 75
    assert pkg["interrupted"] is True
    assert pkg["evidence_hash"].startswith("sha256:")

    # 원본 음성은 포함되지 않는다 (메시지정의서 1절 원칙)
    assert pkg["audio_archive"]["included"] is False
    assert "산업안전보건법 제41조" in " ".join(pkg["legal_basis"])

    kinds = [e["kind"] for e in pkg["timeline"]]
    assert "utterance" in kinds and "assessment" in kinds and "protocol" in kinds

    # 마스킹이 저장 경로에서 적용됐는지 — 패키지에 원본 번호가 남으면 안 된다
    blob = json.dumps(pkg, ensure_ascii=False)
    assert "010-1234-5678" not in blob
    assert "110-234-567890" not in blob
    assert "5678" in blob, "끝 4자리는 사후 대조를 위해 남긴다"


def test_evidence_hash_is_stable_and_content_bound():
    with TestClient(app) as client:
        _run_call(client, "ev-02")
        first = client.get("/evidence/ev-02").json()
        second = client.get("/evidence/ev-02").json()
    assert first["evidence_hash"] == second["evidence_hash"], "같은 기록 → 같은 해시"

    tampered = {k: v for k, v in first.items() if k not in ("evidence_hash", "legal_basis",
                                                            "pii_masking", "audio_archive")}
    tampered["timeline"] = list(tampered["timeline"])
    tampered["timeline"][0] = {**tampered["timeline"][0], "text": "조작된 문장"}
    from app.evidence import _canonical_hash
    assert _canonical_hash(tampered) != first["evidence_hash"], "내용이 바뀌면 해시가 달라져야 한다"


def test_evidence_html_report_renders():
    with TestClient(app) as client:
        _run_call(client, "ev-03")
        r = client.get("/evidence/ev-03.html")
        assert r.status_code == 200
        assert "text/html" in r.headers["content-type"]
        body = r.text
    assert "보이스가드 증거 패키지" in body
    assert "ev-03" in body
    assert "산업안전보건법" in body
    assert "sha256:" in body
    assert "call_interrupt" in body
    assert "010-1234-5678" not in body


def test_evidence_404_for_unknown_session():
    with TestClient(app) as client:
        assert client.get("/evidence/no-such-session").status_code == 404
        assert client.get("/evidence/no-such-session.html").status_code == 404


def test_masking_preserves_non_pii_text():
    assert mask_pii("내가 찾아가서 가만두지 않을 거야") == "내가 찾아가서 가만두지 않을 거야"
    assert mask_pii("3만원 환불해주세요 2026년 8월") == "3만원 환불해주세요 2026년 8월"
    assert "1234-5678" not in mask_pii("010-1234-5678")
    assert mask_pii("") == ""


def test_build_package_handles_empty_session():
    pkg = build_package({"session": {"session_id": "empty", "agent_id": "",
                                     "utterance_count": 0, "interrupted": 0},
                         "utterances": [], "assessments": []})
    assert pkg["timeline"] == []
    assert pkg["peak_risk"]["score"] == 0
    html = render_html(pkg)
    assert "기록 없음" in html
