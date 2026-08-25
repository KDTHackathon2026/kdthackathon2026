"""규칙 기반 mock 공급자 — API 키 없이 전체 파이프라인을 구동하기 위한 기본값.

로컬 판정 신호(유해 판정·하드 카테고리·감정 신호·로컬 위험도)와 전사 텍스트의 표층
키워드를 가중 합산해 그럴듯한 평가 JSON을 만들어 돌려준다. LLM 계약 체결 전 클라이언트
연동 개발·데모 리허설 용도이며, **판단 품질을 보장하지 않는다.**

장애 격리(ResilientProvider)의 강등 대상이기도 하다 — 실제 공급자가 죽어도 이 판정으로
화면이 계속 움직인다.
"""
from __future__ import annotations

import json
import re

# 예외 가드레일 표층 신호 — 실제 판정은 LLM이 맥락으로 하고, mock은 키워드로 흉내만 낸다.
_EMERGENCY_WORDS = (
    "쓰러", "숨을 안", "숨을안", "의식이", "구급차", "응급실", "심정지", "출혈",
    "불이 났", "화재", "가스", "119", "죽어가", "위독", "살려",
)
_VULNERABLE_WORDS = (
    "귀가 잘", "잘 안 들려", "안들려", "어르신", "할머니", "할아버지",
    "장애", "말이 어려", "대신 전화", "보호자", "아들인데", "딸인데",
    "나이가", "여든", "일흔", "치매", "고령", "천천히 좀",
)
_LEGITIMATE_WORDS = (
    "세 번째", "세번째", "몇 번을", "언제 처리", "약속한 날", "안내받았", "민원 넣",
    "감사 청구", "국민신문고", "언론", "변호사",
)
_HARD_BLOCKERS = ("threat", "harass")   # 예외를 무효화하는 하드 카테고리
# 표층 위협 표현 — 로컬 판정이 threat을 놓쳐도 mock이 예외로 빼주지 않게 한다.
# (mock은 맥락을 못 읽으므로, 예외 쪽으로 틀리는 것을 특히 경계한다)
_THREAT_WORDS = (
    "죽여", "찾아가", "가만두지", "칼", "불 질러", "각오해", "죽는다",
    "때려", "패버", "밟아", "묻어버", "손 봐", "손봐",
)


def _guardrail(transcript: str, score: int = 0) -> dict:
    """표층 키워드로 예외군을 흉내 낸다.

    세 가지를 막는다.
    - 하드 카테고리(협박·성희롱)나 표층 위협 표현이 있으면 어떤 키워드가 있어도 예외가 아니다.
    - '정당한 항의'는 점수가 경고 단계(50) 아래일 때만 인정한다. 폭언이 누적된 통화에서
      "몇 번을 말해야" 같은 표현이 나왔다고 정당한 항의로 볼 수는 없다.
    - '취약계층'은 위험 단계(75) 아래일 때만 인정한다. 고령·대리 민원 신호가 섞였다고
      위험 발화를 전담 채널로 흘려보내면 안 된다.

    **긴급(emergency)만은 점수와 무관하게 인정한다.** 응급 상황의 고성은 절박함이지
    공격이 아니고, 이걸 놓치는 비용이 가장 크다 — 예외 판정의 존재 이유다.
    """
    if any(h in transcript for h in _HARD_BLOCKERS) or \
            any(w in transcript for w in _THREAT_WORDS):
        return {"exempt": False, "category": "none", "reason": "", "route_to": None}
    for words, cat, route, reason in (
        (_EMERGENCY_WORDS, "emergency", "emergency_desk",
         "생명·건강이 걸린 긴급 상황 호소가 확인되어 프로토콜 실행 대상에서 제외"),
        (_VULNERABLE_WORDS, "vulnerable", "senior_desk",
         "의사소통 제약이 있는 취약계층으로 판단되어 전담 채널로 우회"),
        (_LEGITIMATE_WORDS, "legitimate_complaint", None,
         "기관 처리 결과를 향한 정당한 항의로 판단 — 상담사 개인 공격 아님"),
    ):
        if cat == "legitimate_complaint" and score >= 50:
            continue      # 폭언 누적 통화는 정당한 항의로 보지 않는다
        if cat == "vulnerable" and score >= 75:
            continue      # 위험 단계 발화는 취약계층 신호가 있어도 예외로 빼지 않는다
        if any(w in transcript for w in words):
            return {"exempt": True, "category": cat, "reason": reason, "route_to": route}
    return {"exempt": False, "category": "none", "reason": "", "route_to": None}


class MockProvider:
    name = "mock"
    model = "rule-based"

    async def complete_json(self, system: str, user: str) -> str:
        # 자기검증 호출 — mock은 항상 1차 판정을 유지한다 (fail-protect 기본값)
        if "판정 검토자" in system:
            return json.dumps(
                {"verdict": "uphold", "reason": "mock 공급자 — 1차 판정을 유지합니다"},
                ensure_ascii=False,
            )

        local = 0.0
        m = re.search(r"로컬 위험도\(참고\)\]\s*([\d.]+)점", user)
        if m:
            local = float(m.group(1))

        transcript = user.split("[클라이언트")[0]
        score = local
        signals: list[str] = []
        lang, acoustic, context = 50, 0, 20
        if "threat" in transcript:
            score = max(score, 78)
            signals.append("협박성 발언")
            lang += 20
        if "harass" in transcript:
            score = max(score, 76)
            signals.append("성희롱성 발언")
            lang += 20
        if "유해판정" in transcript:
            score = max(score, min(score + 12, 100))
            signals.append("유해 발언 판정 누적")
            context += 10
        if "음량급증" in transcript or "발화속도급증" in transcript:
            score = min(score + 5, 100)
            signals.append("격앙 신호(음량·발화속도)")
            acoustic += 25
        if "말끊김" in transcript:
            score = min(score + 3, 100)
            signals.append("말끊김")
            acoustic += 10
        score = int(max(0, min(100, round(score))))

        guardrail = _guardrail(transcript, score)

        if score >= 75:
            approach = "즉시 이관 준비 — 통화를 관리자에게 인계할 수 있도록 안내"
            lines = [
                "고객님, 지금과 같은 말씀이 계속되시면 상담을 이어드리기 어렵습니다.",
                "해당 내용은 관련 절차에 따라 처리될 수 있음을 안내드립니다.",
                "책임 있는 답변을 드릴 수 있도록 담당 관리자에게 연결해 드리겠습니다.",
            ]
        elif score >= 50:
            approach = "경고 고지 — 녹취 사실을 고지하고 정중히 자제를 요청"
            lines = [
                "고객님, 원활한 상담을 위해 통화 내용이 녹취되고 있음을 안내드립니다.",
                "불편하신 점은 충분히 이해하지만, 고성이나 폭언은 자제 부탁드립니다.",
                "말씀하신 문제를 해결하는 데 집중하겠습니다.",
            ]
        elif score >= 25:
            approach = "진정 유도 — 공감 표현으로 감정을 낮추고 문제 해결로 전환"
            lines = [
                "많이 불편하셨겠습니다. 불편을 드려 죄송합니다.",
                "제가 확인해서 바로 도와드리겠습니다. 잠시만 기다려 주시겠어요?",
            ]
        else:
            approach = "평상 응대 유지"
            lines = ["네 고객님, 문의하신 내용 확인해 드리겠습니다."]

        # 스크립트 교체는 예외가 실제로 인정된 경우로 한정한다. 가드레일의 역할은
        # '통화를 끊는 절차'를 막는 것이지 보호용 대응 화법을 지우는 것이 아니다.
        if guardrail["category"] == "emergency":
            approach = "긴급 전담 채널로 즉시 우회 — 통화를 끊지 않는다"
            lines = [
                "고객님, 바로 도와드리겠습니다. 지금 상황부터 확인할게요.",
                "긴급 담당 부서로 즉시 연결해 드리겠습니다.",
            ]
        elif guardrail["category"] == "vulnerable":
            approach = "전담 상담 채널로 우회 — 천천히 다시 안내"
            lines = [
                "고객님, 제가 천천히 다시 설명드리겠습니다.",
                "더 자세히 도와드릴 수 있는 담당자에게 연결해 드릴게요.",
            ]

        total = lang + acoustic + context
        breakdown = {
            "language": round(lang * 100 / total),
            "acoustic": round(acoustic * 100 / total),
            "context": round(context * 100 / total),
        }
        breakdown["language"] += 100 - sum(breakdown.values())

        rationale = (
            f"로컬 신호({', '.join(signals) if signals else '특이 신호 없음'})와 "
            f"누적 맥락을 종합해 {score}점으로 판단했습니다. "
            "(mock 공급자 — 규칙 기반 간이 판단)"
        )
        return json.dumps(
            {
                "guardrail": guardrail,
                "score": score,
                "rationale": rationale,
                "approach": approach,
                "script_lines": lines,
                "evidence_spans": _evidence(transcript),
                "signal_breakdown": breakdown,
            },
            ensure_ascii=False,
        )


def _evidence(transcript: str, limit: int = 3) -> list[dict]:
    """전사 주석에서 유해 판정이 붙은 발화를 근거로 뽑는다 (mock 수준의 흉내)."""
    out: list[dict] = []
    for line in transcript.splitlines():
        m = re.match(r"#(\d+)\s+(고객|상담사):\s*(.+?)\s*\[(.+)\]\s*$", line.strip())
        if not m or "유해판정" not in m.group(4):
            continue
        tag = "threat" if "threat" in m.group(4) else (
            "harass" if "harass" in m.group(4) else "insult")
        out.append({"seq": int(m.group(1)), "quote": m.group(3)[:60],
                    "weight": 0.6 if tag in ("threat", "harass") else 0.3, "tag": tag})
        if len(out) >= limit:
            break
    return out
