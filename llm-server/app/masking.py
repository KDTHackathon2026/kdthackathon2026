"""개인정보 마스킹 — 저장 직전에 전사 텍스트의 식별 정보를 가린다.

기획서 「보안성 고려」: *통화 텍스트의 전화번호·계좌번호 등은 마스킹하고, 원본 음성의
저장 여부와 보존기간은 기관 정책에 따라 설정한다.*

적용 지점은 **DB 저장 경로 한 곳**이다(storage.save_utterance). 평가에 쓰이는 메모리
맥락은 원문을 유지한다 — 실시간 판정 정확도를 위해서다. 대신 통화가 끝나 디스크에 남는
기록과 증거 패키지에는 마스킹된 텍스트만 실린다.

숫자 마스킹은 끝 4자리를 남긴다(사후 대조 가능성 유지). 판정에 쓰이지 않는 정보이므로
가려도 위험도 판단에 영향이 없다.
"""
from __future__ import annotations

import re

# 휴대폰·유선 전화번호 (구분자 -, ., 공백 허용)
_PHONE = re.compile(r"(?<![\d])(01[016789]|0[2-6][0-5]?)[-.\s]?(\d{3,4})[-.\s]?(\d{4})(?![\d])")
# 주민등록번호 — 구분자를 필수로 둔다. 없이 두면 13자리 계좌번호가 통째로 걸린다.
_RRN = re.compile(r"(?<![\dA-Za-z])(\d{2})(\d{2})(\d{2})[-\s]([1-4]\d{6})(?![\d])")
# 카드번호 4-4-4-4
_CARD = re.compile(r"(?<![\dA-Za-z])(\d{4})[-.\s]?(\d{4})[-.\s]?(\d{4})[-.\s]?(\d{4})(?![\d])")
# 계좌번호 후보 — 구분자로 나뉜 3개 숫자 그룹. 날짜·주문번호와 겹치므로 아래 _is_account가
# 실제 마스킹 여부를 다시 판정한다.
_ACCOUNT = re.compile(r"(?<![\dA-Za-z])(\d{2,6})-(\d{2,6})-(\d{2,6})(?![\d])")
# 이메일
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
# 구분자 없는 긴 숫자열 — 구분자 없이 부른 계좌·카드번호. 11자리 미만은 금액·수량과
# 겹치므로 건드리지 않는다(전화번호는 위 _PHONE이 이미 처리한다).
_BARE_ID = re.compile(r"(?<![\dA-Za-z])\d{11,16}(?![\d])")


def _tail4(*groups: str) -> str:
    digits = "".join(groups)
    return "*" * max(0, len(digits) - 4) + digits[-4:]


def _valid_rrn_date(yy: str, mm: str, dd: str) -> bool:
    return 1 <= int(mm) <= 12 and 1 <= int(dd) <= 31


def _is_account(g1: str, g2: str, g3: str) -> bool:
    """계좌번호로 볼 것인가 — 날짜·주문번호를 잡아먹지 않기 위한 판정.

    증거 패키지의 존재 이유가 '언제 무엇을 안내했는가'인데, 마스킹이 날짜를 지워버리면
    기록의 값어치가 사라진다. 재연결 시 DB에서 맥락을 복원하므로 판정 정확도에도 영향이
    간다("2026-08-24에 처리해준다고 했잖아요"가 "****0824"가 되면 논지가 사라진다).

    두 가지 조건을 건다.
    - 합계 자릿수 10 이상 — 국내 계좌번호는 10~14자리다. 3-4-5월 같은 표현이 걸리지 않는다.
    - 첫 그룹이 4자리 연도(1900~2099)가 아닐 것 — 2026-08-24, 2024-0115-0032 제외
    """
    if len(g1) + len(g2) + len(g3) < 10:
        return False
    if len(g1) == 4 and 1900 <= int(g1) <= 2099:
        return False
    return True


def mask_pii(text: str) -> str:
    """전사 텍스트에서 전화번호·주민번호·카드·계좌·이메일을 마스킹한다.

    순서가 중요하다. 자릿수가 긴 패턴(주민번호·카드)을 먼저 처리해야 전화번호 패턴이
    그 일부를 잘라먹지 않는다.
    """
    if not text:
        return text
    text = _RRN.sub(
        lambda m: (f"{m.group(1)}****-*******"
                   if _valid_rrn_date(m.group(1), m.group(2), m.group(3)) else m.group(0)),
        text)
    text = _CARD.sub(lambda m: _tail4(m.group(1), m.group(2), m.group(3), m.group(4)), text)
    text = _PHONE.sub(lambda m: _tail4(m.group(1), m.group(2), m.group(3)), text)
    text = _ACCOUNT.sub(
        lambda m: (_tail4(m.group(1), m.group(2), m.group(3))
                   if _is_account(m.group(1), m.group(2), m.group(3)) else m.group(0)),
        text)
    text = _BARE_ID.sub(lambda m: _tail4(m.group(0)), text)
    text = _EMAIL.sub(lambda m: m.group(0)[0] + "***@" + m.group(0).split("@", 1)[1], text)
    return text
