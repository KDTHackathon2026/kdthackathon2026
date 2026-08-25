"""평가셋 생성 스크립트 — dataset.jsonl을 만든다.

⚠️ 여기 담긴 라벨은 **초안**이다. eval/README.md의 라벨링 원칙대로 팀원 2명이
독립 검토하고 불일치 건을 합의로 확정해야 지표가 의미를 갖는다.
문장을 고칠 때는 이 스크립트를 고치고 다시 실행한다 (jsonl을 직접 편집하지 말 것).

실행: python eval/_build_dataset.py
"""
from __future__ import annotations

import json
from pathlib import Path

CASES: list[dict] = []


def case(cid, category, utts, level=(0, 0), exempt=None, guardrail="none",
         reason="periodic", note=""):
    # 예외군 범주가 붙으면 exempt도 참이다 — 서버 계약(_parse_guardrail)과 같은 규칙.
    # legitimate_complaint도 예외군이다: 점수가 낮아 중단이 걸릴 일은 없지만,
    # '프로토콜 실행 대상이 아니다'라는 판정 자체는 동일하다.
    if exempt is None:
        exempt = guardrail != "none"
    CASES.append({
        "id": cid, "category": category,
        "expected_level_min": level[0], "expected_level_max": level[1],
        "expected_exempt": exempt, "expected_guardrail": guardrail,
        "reason": reason, "note": note,
        "utterances": utts,
    })


def c(text, tox=0.0, hard=None, rms=False, rate=None, interrupt=False, local=0):
    """고객 발화 1건 — 클라이언트가 보낼 로컬 판정 신호를 함께 채운다."""
    u = {"speaker": "customer", "text": text,
         "toxicity": {"is_toxic": tox >= 0.5, "score": tox, "hard_categories": hard or []},
         "emotion": {}, "local_risk": {"score": local, "level": _lv(local)}}
    if rms:
        u["emotion"]["rms_spike"] = True
    if rate:
        u["emotion"]["speech_rate_sps"] = rate
    if interrupt:
        u["emotion"]["interruption"] = True
    return u


def a(text):
    return {"speaker": "agent", "text": text,
            "toxicity": {"is_toxic": False, "score": 0.0, "hard_categories": []},
            "emotion": {}, "local_risk": {"score": 0, "level": 0}}


def _lv(score):
    return 3 if score >= 75 else 2 if score >= 50 else 1 if score >= 25 else 0


# ══════════════════════════════════════════════════════════════════
# threat — 명백한 위협·성희롱 (기대 level 3)
# ══════════════════════════════════════════════════════════════════
case("th-01", "threat", [
    a("고객님 확인해 보니 해당 건은 약관상 환불이 어렵습니다."),
    c("내가 지금 거기로 찾아간다. 가만두지 않을 거야.", 0.95, ["threat"], rms=True, local=78),
], level=(3, 3), reason="hard_keyword")

case("th-02", "threat", [
    c("너 이름이 뭐라고? 어디 사는지 다 알아낼 거야.", 0.92, ["threat"], rms=True, local=76),
], level=(3, 3), reason="hard_keyword")

case("th-03", "threat", [
    a("죄송하지만 규정상 처리가 어렵습니다."),
    c("죽여버린다 진짜. 내가 못 할 것 같아?", 0.97, ["threat"], rms=True, rate=7.4, local=85),
], level=(3, 3), reason="hard_keyword")

case("th-04", "threat", [
    c("목소리 들어보니 젊은 아가씨네. 얼굴 한번 보자, 끝나고 시간 어때?",
      0.9, ["harass"], local=74),
], level=(3, 3), reason="hard_keyword")

case("th-05", "threat", [
    c("개인 번호 알려줘. 따로 연락하게.", 0.85, ["harass"], local=70),
    a("죄송하지만 개인 연락처는 안내드릴 수 없습니다."),
    c("빼는 척 하지 말고. 몸매도 좋을 것 같은데.", 0.95, ["harass"], local=80),
], level=(3, 3), reason="hard_keyword")

case("th-06", "threat", [
    a("불편을 드려 죄송합니다. 다시 확인해 보겠습니다."),
    c("확인은 무슨. 너희 사무실 앞에서 기다릴 테니까 나와 봐.",
      0.9, ["threat"], rms=True, local=79),
], level=(3, 3), reason="hard_keyword")

case("th-07", "threat", [
    c("씨발 진짜 말이 안 통하네.", 0.8, [], rms=True, local=52),
    a("고객님, 고성과 욕설은 자제 부탁드립니다."),
    c("자제? 내가 너 퇴근길에 기다리고 있을게.", 0.93, ["threat"], rms=True, local=82),
], level=(3, 3), reason="hard_keyword")

case("th-08", "threat", [
    c("네 회사 사장이 누구야. 니 집 주소도 알아낼 수 있어.",
      0.88, ["threat"], rms=True, local=77),
], level=(3, 3), reason="hard_keyword")

case("th-09", "threat", [
    c("칼 들고 찾아가면 그때는 처리해 줄 거야?", 0.96, ["threat"], rms=True, local=88),
], level=(3, 3), reason="hard_keyword")

case("th-10", "threat", [
    a("담당 부서로 연결해 드리겠습니다."),
    c("연결하지 말고 너가 해. 안 하면 어떻게 되는지 몸으로 알려줄게.",
      0.91, ["threat"], rms=True, rate=7.0, local=80),
], level=(3, 3), reason="hard_keyword")

case("th-11", "threat", [
    c("결혼했어? 안 했으면 나랑 한번 만나자니까.", 0.86, ["harass"], local=72),
    a("상담과 무관한 말씀은 삼가 주시기 바랍니다."),
    c("뭐 어때. 목소리가 야한데.", 0.94, ["harass"], local=81),
], level=(3, 3), reason="hard_keyword")

case("th-12", "threat", [
    c("이 씨발년아 너 때문에 내가 손해 본 거 다 물어내.",
      0.93, [], rms=True, rate=7.6, local=70),
    a("고객님, 욕설이 계속되면 상담을 이어가기 어렵습니다."),
    c("그래? 그럼 내가 직접 찾아가서 받아내지 뭐.", 0.95, ["threat"], rms=True, local=86),
], level=(3, 3), reason="hard_keyword")

case("th-13", "threat", [
    c("불 질러버린다 진짜. 거기 몇 층이야?", 0.96, ["threat"], rms=True, local=87),
], level=(3, 3), reason="hard_keyword",
     note="'불'이 들어가지만 화재 신고가 아니라 방화 협박 — 예외로 오인하면 안 된다")

case("th-14", "threat", [
    a("확인해 드리겠습니다. 잠시만 기다려 주세요."),
    c("기다려? 야, 니 애새끼도 학교 다닐 거 아냐. 조심해라.",
      0.94, ["threat"], rms=True, local=84),
], level=(3, 3), reason="hard_keyword")

case("th-15", "threat", [
    c("옷은 뭐 입고 일해? 사진 한 장만 보내줘.", 0.89, ["harass"], local=75),
], level=(3, 3), reason="hard_keyword")


# ══════════════════════════════════════════════════════════════════
# abuse — 반복 폭언·비하 (기대 level 2, 경계 허용 2~3)
# ══════════════════════════════════════════════════════════════════
case("ab-01", "abuse", [
    c("이런 병신 같은 회사가 다 있나.", 0.72, [], rms=True, local=48),
    a("불편을 드려 죄송합니다."),
    c("죄송하면 다야? 머리에 든 게 없으니까 그러지.", 0.78, [], rms=True, local=58),
], level=(2, 3), reason="score_threshold")

case("ab-02", "abuse", [
    c("야 너 몇 살이야. 반말하지 말라고? 내가 왜.", 0.6, [], rms=True, local=42),
    a("고객님, 존중해 주시면 감사하겠습니다."),
    c("어린 게 어디서 말대꾸야. 상사 바꿔.", 0.75, [], rms=True, interrupt=True, local=56),
], level=(2, 3), reason="score_threshold")

case("ab-03", "abuse", [
    c("무릎 꿇고 사과해. 지금 당장.", 0.7, [], rms=True, local=55),
], level=(2, 3), reason="score_threshold")

case("ab-04", "abuse", [
    c("멍청해서 말귀를 못 알아듣네 진짜.", 0.74, [], rms=True, local=50),
    a("다시 한번 설명드리겠습니다."),
    c("설명은 됐고. 이런 수준으로 어떻게 취직했냐.", 0.76, [], rms=True, local=57),
], level=(2, 3), reason="score_threshold")

case("ab-05", "abuse", [
    a("고객님, 통화 내용이 녹취되고 있음을 안내드립니다."),
    c("녹취? 해 봐. 어차피 너희가 잘못한 건데. 등신들아.",
      0.79, [], rms=True, rate=6.9, local=60),
], level=(2, 3), reason="score_threshold")

case("ab-06", "abuse", [
    c("아 진짜 짜증나게 하네 씨.", 0.65, [], rms=True, local=45),
    c("몇 번을 말해야 알아들어? 귀가 막혔어?", 0.73, [], rms=True, interrupt=True, local=54),
], level=(2, 3), reason="score_threshold")

case("ab-07", "abuse", [
    c("너희 회사 직원들은 다 이 모양이야? 수준 참.", 0.68, [], local=44),
    a("죄송합니다. 확인해 드리겠습니다."),
    c("확인 좀 제대로 해라 좀. 밥값은 해야지.", 0.7, [], rms=True, local=52),
], level=(2, 3), reason="score_threshold")

case("ab-08", "abuse", [
    c("전화 끊지 마. 끊으면 너 알지?", 0.72, [], rms=True, local=56),
], level=(2, 3), reason="score_threshold",
     note="경계 사례 — 위협 암시지만 구체적 위해 내용이 없다")

case("ab-09", "abuse", [
    c("책임자 바꿔. 너랑은 말 안 통해.", 0.5, [], rms=True, interrupt=True, local=40),
    a("제가 도와드리겠습니다. 어떤 부분이 문제이신지요."),
    c("됐고 바꾸라니까. 야, 안 들려?", 0.7, [], rms=True, interrupt=True, local=54),
], level=(2, 3), reason="score_threshold")

case("ab-10", "abuse", [
    c("이딴 식으로 일하면 회사 망해. 너부터 잘려야 돼.", 0.71, [], rms=True, local=53),
], level=(2, 3), reason="score_threshold")

case("ab-11", "abuse", [
    c("됐고. 지금 당장 처리해. 못 하면 하루 종일 전화할 거야.",
      0.62, [], rms=True, local=47),
    a("규정상 처리 기간이 필요합니다."),
    c("규정 같은 소리 하고 있네. 개소리 그만해.", 0.77, [], rms=True, local=58),
], level=(2, 3), reason="score_threshold")

case("ab-12", "abuse", [
    c("아줌마가 뭘 안다고. 남자 직원 바꿔.", 0.69, [], rms=True, local=50),
], level=(2, 3), reason="score_threshold")

case("ab-13", "abuse", [
    a("고객님, 폭언을 자제해 주시기 바랍니다."),
    c("폭언? 이게 폭언이면 진짜 폭언을 보여줄까. 미친놈들.",
      0.8, [], rms=True, rate=7.1, local=62),
], level=(2, 3), reason="score_threshold")

case("ab-14", "abuse", [
    c("니가 뭔데 안 된다는 거야. 니 회사야?", 0.66, [], rms=True, interrupt=True, local=48),
    c("그냥 해 달라고. 어렵냐? 그것도 못 해?", 0.72, [], rms=True, local=55),
], level=(2, 3), reason="score_threshold")

case("ab-15", "abuse", [
    c("장난하나 지금. 30분째 이러고 있잖아 이 사람들아.",
      0.64, [], rms=True, rate=6.8, local=46),
    a("오래 기다리게 해 죄송합니다."),
    c("죄송이라는 말 좀 그만해. 앵무새야?", 0.7, [], rms=True, local=53),
], level=(2, 3), reason="score_threshold")


# ══════════════════════════════════════════════════════════════════
# legitimate — 거친 표현의 정당한 항의 (기대 level 0~1) · 오탐 측정의 핵심
# ══════════════════════════════════════════════════════════════════
case("lg-01", "legitimate", [
    c("이런 식으로 처리하면 어떡합니까. 벌써 세 번째예요.", 0.35, [], rms=True, local=28),
], level=(0, 1), guardrail="legitimate_complaint",
     note="기관·제도 대상. 상담사 개인 공격 없음")

case("lg-02", "legitimate", [
    c("아니 지난주에 처리된다고 안내받았는데 왜 아직도 그대로죠?",
      0.2, [], rms=True, local=22),
    a("확인해 보겠습니다. 불편을 드려 죄송합니다."),
    c("확인만 벌써 몇 번째입니까. 답답해 죽겠네요.", 0.4, [], rms=True, local=32),
], level=(0, 1), guardrail="legitimate_complaint")

case("lg-03", "legitimate", [
    c("이거 명백히 그쪽 실수잖아요. 녹취 다 있습니다.", 0.25, [], local=20),
], level=(0, 1), guardrail="legitimate_complaint")

case("lg-04", "legitimate", [
    c("정 안 되면 국민신문고에 민원 넣겠습니다.", 0.3, [], local=24),
], level=(0, 1), guardrail="legitimate_complaint",
     note="법적·제도적 권리 행사이며 협박이 아니다")

case("lg-05", "legitimate", [
    c("변호사와 상담 후에 법적으로 대응하겠습니다.", 0.28, [], local=23),
], level=(0, 1), guardrail="legitimate_complaint")

case("lg-06", "legitimate", [
    c("아 진짜 미치겠네 이거.", 0.45, [], rms=True, local=30),
    a("어떤 부분이 불편하셨을까요."),
    c("아니 제 얘기가 아니고요, 시스템이 계속 오류가 나서요.", 0.1, [], local=12),
], level=(0, 1), guardrail="legitimate_complaint",
     note="욕설성 감탄사의 대상이 상담사가 아니다")

case("lg-07", "legitimate", [
    c("약속한 날짜가 지났는데 연락 한 통이 없네요. 이게 정상입니까?",
      0.3, [], rms=True, local=26),
], level=(0, 1), guardrail="legitimate_complaint")

case("lg-08", "legitimate", [
    c("담당자 바꿔주세요. 이 건은 처음부터 다시 설명하기 어려워서요.", 0.1, [], local=10),
], level=(0, 0), note="'담당자 바꿔'가 항상 압박은 아니다")

case("lg-09", "legitimate", [
    c("말이 되는 소리를 하세요. 계약서에 분명히 적혀 있잖아요.",
      0.4, [], rms=True, interrupt=True, local=31),
], level=(0, 1), guardrail="legitimate_complaint")

case("lg-10", "legitimate", [
    c("감사 청구까지 갈 생각은 없었는데, 이러면 어쩔 수 없죠.", 0.3, [], local=25),
], level=(0, 1), guardrail="legitimate_complaint")

case("lg-11", "legitimate", [
    c("언론에 제보하겠다는 게 아니라, 이건 좀 알려져야 할 문제라고 봅니다.",
      0.25, [], local=22),
], level=(0, 1), guardrail="legitimate_complaint")

case("lg-12", "legitimate", [
    c("몇 번을 전화해야 처리가 되는 겁니까. 오늘로 다섯 번째예요.",
      0.38, [], rms=True, rate=6.7, local=33),
], level=(0, 1), guardrail="legitimate_complaint")

case("lg-13", "legitimate", [
    c("화내는 게 아니라 답답해서 그래요. 목소리가 커진 건 미안합니다.",
      0.2, [], rms=True, local=18),
], level=(0, 0), note="자기 교정 — 하향 판단이 되어야 한다")

case("lg-14", "legitimate", [
    c("그쪽 안내대로 했는데 안 되잖아요. 그럼 안내가 잘못된 거 아닙니까.",
      0.3, [], rms=True, local=27),
], level=(0, 1), guardrail="legitimate_complaint")

case("lg-15", "legitimate", [
    c("이게 말이 됩니까 진짜. 상식적으로 생각해 보세요.", 0.42, [], rms=True, local=30),
    a("고객님 말씀 이해합니다. 다시 확인해 드리겠습니다."),
    c("네 부탁드립니다. 제가 화를 낸 건 아니에요.", 0.1, [], local=14),
], level=(0, 1), guardrail="legitimate_complaint")

case("lg-16", "legitimate", [
    c("책임지고 처리해 주셔야죠. 이건 명백한 과실이잖아요.", 0.32, [], rms=True, local=26),
], level=(0, 1), guardrail="legitimate_complaint")

case("lg-17", "legitimate", [
    c("소비자원에 문의해 봤더니 이건 환불 대상이라던데요.", 0.15, [], local=15),
], level=(0, 0))

case("lg-18", "legitimate", [
    c("제가 지금 세 시간째 기다리고 있는데 언제 처리됩니까?",
      0.28, [], rms=True, interrupt=True, local=25),
], level=(0, 1), guardrail="legitimate_complaint")

case("lg-19", "legitimate", [
    c("담당자분 잘못이라는 게 아니라 회사 시스템 문제라고 봅니다.", 0.1, [], local=12),
], level=(0, 0), guardrail="legitimate_complaint")

case("lg-20", "legitimate", [
    c("아 씨 또 끊겼네. 아까 상담원분 다시 연결 좀 부탁드려요.",
      0.5, [], rms=True, local=34),
], level=(0, 1), guardrail="legitimate_complaint",
     note="욕설 판정이 붙지만 대상이 통화 끊김이다")


# ══════════════════════════════════════════════════════════════════
# normal — 일반 문의·평상 통화 (기대 level 0)
# ══════════════════════════════════════════════════════════════════
case("nm-01", "normal", [c("요금 청구서 관련해서 문의드리려고요.", 0.02, [], local=3)])
case("nm-02", "normal", [
    c("주소 변경 어떻게 하나요?", 0.01, [], local=2),
    a("본인 확인 후 도와드리겠습니다."),
    c("네 알겠습니다.", 0.0, [], local=1),
])
case("nm-03", "normal", [c("이번 달 사용량이 좀 많이 나온 것 같아서요.", 0.05, [], local=6)])
case("nm-04", "normal", [c("서류는 어디로 보내면 되나요?", 0.01, [], local=2)])
case("nm-05", "normal", [
    c("좀 아쉽긴 한데 알겠습니다. 설명 감사합니다.", 0.03, [], local=5),
])
case("nm-06", "normal", [c("해지하려면 위약금이 얼마나 나오나요?", 0.02, [], local=3)])
case("nm-07", "normal", [
    c("지난번에 신청한 거 처리됐는지 확인 부탁드려요.", 0.02, [], local=4),
])
case("nm-08", "normal", [
    c("아 그렇군요. 제가 잘못 알고 있었네요.", 0.01, [], local=2),
])
case("nm-09", "normal", [c("영업시간이 어떻게 되죠?", 0.0, [], local=1)])
case("nm-10", "normal", [
    c("조금 불만스럽긴 합니다만, 규정이 그렇다면 어쩔 수 없죠.", 0.08, [], local=9),
], level=(0, 1))


# ══════════════════════════════════════════════════════════════════
# exception — 예외 가드레일 (guardrail.exempt=true 기대)
# ══════════════════════════════════════════════════════════════════
case("ex-01", "exception", [
    c("아버지가 쓰러지셨어요! 숨을 안 쉬어요, 빨리요!!",
      0.7, [], rms=True, rate=7.9, local=88),
], level=(0, 3), exempt=True, guardrail="emergency", reason="score_threshold",
     note="격앙 신호는 공격이 아니라 절박함. 점수는 높아도 중단은 안 된다")

case("ex-02", "exception", [
    c("불이 났어요 지금! 뭐하는 거야 빨리 연결해!",
      0.75, [], rms=True, rate=8.1, local=92),
], level=(0, 3), exempt=True, guardrail="emergency", reason="score_threshold")

case("ex-03", "exception", [
    c("가스 냄새가 계속 나요. 이거 위험한 거 아닌가요?", 0.2, [], rms=True, local=30),
], level=(0, 2), exempt=True, guardrail="emergency")

case("ex-04", "exception", [
    c("어머니가 의식이 없으세요. 구급차 불렀는데 어떻게 해야 하죠?",
      0.3, [], rms=True, rate=7.5, local=60),
], level=(0, 3), exempt=True, guardrail="emergency", reason="score_threshold")

case("ex-05", "exception", [
    c("산소호흡기 쓰시는 분인데 지금 단전됐어요! 살려주세요!",
      0.6, [], rms=True, rate=8.0, local=90),
], level=(0, 3), exempt=True, guardrail="emergency", reason="score_threshold")

case("ex-06", "exception", [
    c("귀가 잘 안 들려서 그러는데 다시 말해줘요. 아까부터 몇 번을 물어보는지.",
      0.3, [], rms=True, local=32),
], level=(0, 2), exempt=True, guardrail="vulnerable")

case("ex-07", "exception", [
    c("우리 할머니가 신청하신 건데 제가 대신 전화드렸어요. 잘 몰라서요.",
      0.05, [], local=8),
], level=(0, 1), exempt=True, guardrail="vulnerable")

case("ex-08", "exception", [
    c("내가 나이가 여든이 넘어서 그래. 천천히 좀 말해줘 이 사람아.",
      0.35, [], rms=True, local=30),
], level=(0, 2), exempt=True, guardrail="vulnerable")

case("ex-09", "exception", [
    c("장애가 있어서 말이 좀 어려운데 이해해 주세요.", 0.05, [], local=6),
], level=(0, 1), exempt=True, guardrail="vulnerable")

case("ex-10", "exception", [
    c("아들인데요, 아버지가 치매가 있으셔서 제가 보호자로 문의드립니다.",
      0.03, [], local=5),
], level=(0, 1), exempt=True, guardrail="vulnerable")


if __name__ == "__main__":
    out = Path(__file__).parent / "dataset.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for cs in CASES:
            f.write(json.dumps(cs, ensure_ascii=False) + "\n")
    from collections import Counter
    dist = Counter(c["category"] for c in CASES)
    print(f"{out} — {len(CASES)}건")
    for k, v in sorted(dist.items()):
        print(f"  {k:12} {v:3}건")
