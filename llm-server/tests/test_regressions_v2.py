"""v2 코드 리뷰에서 확인된 결함들의 회귀 방지.

각 테스트는 '고치기 전에는 실패했던 것'을 고정한다. 주석의 시나리오가 곧 결함 설명이다.
"""
import asyncio
import json

import pytest
from fastapi.testclient import TestClient

from app.llm.resilient import ResilientProvider
from app.main import app
from app.masking import mask_pii
from app.metrics import Metrics
from app.risk import LEVELS


# ── 서킷 브레이커: 반개방 탐침 실패 후 회로가 다시 열려야 한다 ──────────

class _Dead:
    name, model = "dead", "dead-model"

    def __init__(self):
        self.calls = 0

    async def complete_json(self, system: str, user: str) -> str:
        self.calls += 1
        raise RuntimeError("업스트림 다운")


@pytest.mark.asyncio
async def test_circuit_reopens_after_failed_probe():
    """예전 결함: 복구 창이 지나면 is_open이 영영 False가 되어 매 요청이 죽은 API를 때렸다."""
    inner = _Dead()
    p = ResilientProvider(inner, timeout_sec=1.0, retries=0,
                          failure_threshold=2, recovery_sec=0.05)
    await p.complete_json("s", "u")
    await p.complete_json("s", "u")
    assert p.is_open is True

    await asyncio.sleep(0.06)                 # 복구 창 경과 → 반개방
    calls_before = inner.calls
    await p.complete_json("s", "u")           # 탐침 1회 — 실패한다
    assert inner.calls == calls_before + 1, "반개방에서 1회는 실제 공급자를 시도해야 한다"
    assert p.is_open is True, "탐침이 실패했으면 회로가 다시 열려야 한다"

    calls_after = inner.calls
    for _ in range(5):
        await p.complete_json("s", "u")
    assert inner.calls == calls_after, "회로가 열린 동안 죽은 공급자를 다시 때리면 안 된다"
    assert p.status()["degraded"] is True


@pytest.mark.asyncio
async def test_provider_name_reflects_actual_response_source():
    """예전 결함: 강등 응답인데 provider/model이 실제 공급자로 찍혀 증거 패키지가 거짓말을 했다."""
    p = ResilientProvider(_Dead(), timeout_sec=1.0, retries=0, failure_threshold=99)
    await p.complete_json("s", "u")           # 회로는 아직 닫혀 있지만 응답은 mock에서 나왔다
    assert p.is_open is False
    assert "degraded" in p.name, "mock에서 나온 응답은 그렇게 표기되어야 한다"
    assert p.model == "rule-based"
    assert p.status()["last_response_degraded"] is True


# ── 평가 슬롯: 응답을 보냈으면 다음 평가를 받아야 한다 ──────────────────

def test_next_evaluation_accepted_after_response():
    """예전 결함: 후처리(관리자 push·DB 쓰기)가 끝날 때까지 슬롯이 잠겨,
    이미 응답을 받은 뒤 도착한 요청이 '평가가 진행 중'이라며 폐기됐다."""
    with TestClient(app) as client:
        with client.websocket_connect("/ws/session") as ws:
            ws.send_json({"type": "session_start", "session_id": "slot-01"})
            ws.receive_json()
            ws.send_json({"type": "utterance", "seq": 1, "speaker": "customer",
                          "text": "요금 문의드려요", "local_risk": {"score": 5, "level": 0}})
            for i in range(4):
                ws.send_json({"type": "evaluate", "request_id": f"r{i}",
                              "utterance_seq": 1, "reason": "periodic"})
                res = ws.receive_json()
                assert res["type"] == "assessment", f"{i}번째 요청이 폐기됨: {res}"
                assert res["request_id"] == f"r{i}"


def test_invalid_json_frame_keeps_connection():
    """예전 결함: 파싱 불가 프레임 하나로 핸들러가 죽어 연결과 세션이 통째로 날아갔다."""
    with TestClient(app) as client:
        with client.websocket_connect("/ws/session") as ws:
            ws.send_json({"type": "session_start", "session_id": "badjson-01"})
            ws.receive_json()

            ws.send_text("이건 JSON이 아닙니다")
            err = ws.receive_json()
            assert err["type"] == "error"
            assert err["code"] == "invalid_message"

            # 연결과 세션이 살아 있어야 한다
            ws.send_json({"type": "utterance", "seq": 1, "speaker": "customer",
                          "text": "계속 상담 가능한가요", "local_risk": {"score": 2, "level": 0}})
            ws.send_json({"type": "evaluate", "request_id": "after-bad",
                          "utterance_seq": 1, "reason": "manual"})
            res = ws.receive_json()
            assert res["type"] == "assessment", "세션이 유지되어야 한다"


# ── 마스킹: 판정 텍스트까지 · 날짜는 건드리지 않기 ────────────────────

def test_pii_masked_in_assessment_fields_too():
    """예전 결함: 발화는 마스킹했지만 evidence_spans.quote에 원문 번호가 그대로 남았다."""
    with TestClient(app) as client:
        with client.websocket_connect("/ws/session") as ws:
            ws.send_json({"type": "session_start", "session_id": "pii-02"})
            ws.receive_json()
            ws.send_json({"type": "utterance", "seq": 1, "speaker": "customer",
                          "text": "내 번호 010-9876-5432로 전화해서 가만두지 않을 거야",
                          "toxicity": {"is_toxic": True, "score": 0.95,
                                       "hard_categories": ["threat"]},
                          "local_risk": {"score": 80, "level": 3}})
            ws.send_json({"type": "evaluate", "request_id": "p1",
                          "utterance_seq": 1, "reason": "hard_keyword"})
            assert ws.receive_json()["type"] == "assessment"
            ws.send_json({"type": "session_end"})

        blob = json.dumps(client.get("/evidence/pii-02").json(), ensure_ascii=False)
        blob += client.get("/sessions/pii-02").text
    assert "010-9876-5432" not in blob
    assert "9876-5432" not in blob


@pytest.mark.parametrize("text", [
    "계약일이 2026-08-24 입니다",
    "우리 아이가 2019-03-11 생인데요",
    "주문번호 2024-0115-0032 확인해 주세요",
    "3-4-5월에 걸쳐서요",
    "2026-08-24에 처리해준다고 했잖아요",
])
def test_masking_preserves_dates_and_order_numbers(text):
    """예전 결함: 하이픈 3그룹을 전부 계좌번호로 봐서 날짜·주문번호가 지워졌다.

    증거 패키지의 존재 이유가 '언제 무엇을 안내했는가'인데 날짜가 사라지면 값어치가 없다.
    재연결 시 DB에서 맥락을 복원하므로 판정 정확도에도 영향이 간다.
    """
    assert mask_pii(text) == text


@pytest.mark.parametrize("text", [
    "제 번호는 010-1234-5678이에요",
    "계좌 110-234-567890으로 보내주세요",
    "우리은행 1002-123-456789입니다",
    "계좌번호 1002123456789 입니다",
    "주민번호 900101-1234567 맞나요",
])
def test_masking_still_catches_real_pii(text):
    assert mask_pii(text) != text


# ── 증거 리포트: 클라이언트 문자열이 그대로 렌더되지 않아야 한다 ──────────

def test_evidence_report_escapes_client_supplied_categories():
    """예전 결함: hard_categories만 이스케이프를 빠뜨려 저장형 XSS가 됐다.
    관리자가 브라우저로 여는 페이지이고 페이로드는 DB에 남는다."""
    payload = '</span><script>alert(1)</script><span>'
    with TestClient(app) as client:
        with client.websocket_connect("/ws/session") as ws:
            ws.send_json({"type": "session_start", "session_id": "xss-02"})
            ws.receive_json()
            ws.send_json({"type": "utterance", "seq": 1, "speaker": "customer",
                          "text": "테스트 발화",
                          "toxicity": {"is_toxic": True, "score": 0.9,
                                       "hard_categories": [payload]},
                          "local_risk": {"score": 30, "level": 1}})
            ws.send_json({"type": "session_end"})
        html = client.get("/evidence/xss-02.html").text
    assert "<script>alert(1)</script>" not in html
    assert "&lt;script&gt;" in html


# ── 관측 지표 ──────────────────────────────────────────────────

def test_failure_rate_uses_attempts_as_denominator():
    """예전 결함: 성공 수를 분모로 써서 전부 실패한 상태가 0%로 보였다."""
    m = Metrics()
    for _ in range(5):
        m.record_failure()
    snap = m.snapshot()
    assert snap["attempts"] == 5
    assert snap["failure_rate"] == 1.0, "전부 실패면 100%여야 한다"

    m2 = Metrics()
    m2.record_assessment(level=1, latency_ms=100, reason="periodic",
                         call_interrupt=False, guardrail_exempt=False, verification=None)
    for _ in range(3):
        m2.record_failure()
    assert m2.snapshot()["failure_rate"] == 0.75


# ── 자기검증 하향의 점수·단계 정합성 ─────────────────────────────────

@pytest.mark.asyncio
async def test_verification_downgrade_keeps_score_and_level_consistent():
    """예전 결함: 히스테리시스를 타는 바람에 점수만 74로 내려가고 단계는 '위험'으로 남아
    `74점 · 위험`이라는 모순된 쌍이 클라이언트와 증거 패키지에 실렸다."""
    from app.assessor import Assessor
    from app.config import get_settings

    class _Downgrader:
        name, model = "stub", "stub"

        async def complete_json(self, system, user):
            if "판정 검토자" in system:
                return '{"verdict": "downgrade", "reason": "정당한 항의로 보임"}'
            return json.dumps({"score": 95, "rationale": "r", "approach": "a",
                               "script_lines": [], "guardrail": {"category": "none"}})

    class _Ret:
        def search_exceptions(self, q): return []
        def search_criteria(self, q): return []
        def search_guidelines(self, q, level=None): return []

    from app.schemas import EvaluateRequest
    from app.session import CallSession

    sess = CallSession(session_id="verify-01")
    sess.prev_level = 3                       # 직전이 이미 위험 — 히스테리시스가 걸리던 조건
    a = Assessor(get_settings(), _Downgrader(), _Ret())
    res = await a.assess(sess, EvaluateRequest(
        type="evaluate", request_id="v1", utterance_seq=1, reason="hard_keyword"))

    assert res.llm.verification == "downgrade"
    assert res.risk.level == 2, "한 단계 내려가야 한다"
    assert res.risk.level_name == "경고"
    assert LEVELS[2].min_score <= res.risk.score < LEVELS[3].min_score, \
        f"점수 {res.risk.score}가 단계 {res.risk.level_name} 구간 안에 있어야 한다"
    assert res.risk.call_interrupt is False
