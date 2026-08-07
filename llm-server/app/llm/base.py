"""LLM 공급자 추상 인터페이스 — 모델 미정 유지를 위한 교체 지점."""
from __future__ import annotations

from typing import Protocol


class LLMProvider(Protocol):
    """공급자 어댑터가 구현해야 하는 계약.

    complete_json은 system/user 프롬프트를 받아 JSON 텍스트(문자열)를 돌려준다.
    파싱·검증은 호출 측(assessor)이 담당한다.
    """

    name: str
    model: str

    async def complete_json(self, system: str, user: str) -> str: ...
