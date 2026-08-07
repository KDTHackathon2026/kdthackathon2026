"""규칙 기반 mock 공급자 — API 키 없이 전체 파이프라인을 구동하기 위한 기본값.

로컬 판정 신호(유해 판정·하드 카테고리·감정 신호·로컬 위험도)를 가중 합산해
그럴듯한 평가 JSON을 만들어 돌려준다. LLM 계약 체결 전 클라이언트 연동 개발·
데모 리허설 용도이며, 판단 품질을 보장하지 않는다.
"""
from __future__ import annotations

import json
import re


class MockProvider:
    name = "mock"
    model = "rule-based"

    async def complete_json(self, system: str, user: str) -> str:
        # user 프롬프트에서 신호 추출 (프롬프트 템플릿 형식에 의존하는 간이 파서)
        local = 0.0
        m = re.search(r"로컬 위험도\(참고\)\]\s*([\d.]+)점", user)
        if m:
            local = float(m.group(1))

        transcript = user.split("[클라이언트")[0]
        score = local
        signals: list[str] = []
        if "threat" in transcript:
            score = max(score, 78)
            signals.append("협박성 발언")
        if "harass" in transcript:
            score = max(score, 76)
            signals.append("성희롱성 발언")
        if "유해판정" in transcript:
            score = max(score, min(score + 12, 100))
            signals.append("유해 발언 판정 누적")
        if "음량급증" in transcript or "발화속도급증" in transcript:
            score = min(score + 5, 100)
            signals.append("격앙 신호(음량·발화속도)")
        if "말끊김" in transcript:
            score = min(score + 3, 100)
            signals.append("말끊김")
        score = int(max(0, min(100, round(score))))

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

        rationale = (
            f"로컬 신호({', '.join(signals) if signals else '특이 신호 없음'})와 "
            f"누적 맥락을 종합해 {score}점으로 판단했습니다. "
            "(mock 공급자 — 규칙 기반 간이 판단)"
        )
        return json.dumps(
            {"score": score, "rationale": rationale, "approach": approach, "script_lines": lines},
            ensure_ascii=False,
        )
