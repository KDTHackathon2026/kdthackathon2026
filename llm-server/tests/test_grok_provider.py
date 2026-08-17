"""Grok(xAI) 공급자 테스트 — httpx MockTransport로 실제 API 호출 없이 검증.

xAI는 OpenAI 호환이지만 max_tokens가 deprecated이므로 max_completion_tokens를
보내야 한다. 요청 형태가 어긋나면 실제 키를 넣는 순간 조용히 실패하므로 고정한다.
"""
import asyncio
import json

import httpx
import pytest

from app.config import Settings
from app.llm.factory import create_provider
from app.llm.grok_provider import GrokProvider


def _provider(handler, **kw):
    return GrokProvider("test-key", "grok-4.6", 400,
                        transport=httpx.MockTransport(handler), **kw)


def test_request_shape_and_response_parsing():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("authorization")
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={
            "choices": [{"message": {"content": '{"score": 42}'}}]
        })

    out = asyncio.run(_provider(handler).complete_json("시스템 지시", "통화 전사"))

    assert out == '{"score": 42}'
    assert seen["url"] == "https://api.x.ai/v1/chat/completions"
    assert seen["auth"] == "Bearer test-key"

    body = seen["body"]
    assert body["model"] == "grok-4.6"
    # xAI에서 max_tokens는 deprecated — max_completion_tokens여야 한다
    assert body["max_completion_tokens"] == 400
    assert "max_tokens" not in body
    assert body["response_format"] == {"type": "json_object"}
    # Grok 4.x는 추론을 끌 수 없어 기본 high면 실시간에 못 쓴다 — low를 보내야 한다
    assert body["reasoning_effort"] == "low"
    assert [m["role"] for m in body["messages"]] == ["system", "user"]
    assert body["messages"][0]["content"] == "시스템 지시"
    assert body["messages"][1]["content"] == "통화 전사"


def test_reasoning_effort_is_configurable_and_omittable():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.setdefault("bodies", []).append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}]})

    asyncio.run(_provider(handler, reasoning_effort="high").complete_json("s", "u"))
    assert seen["bodies"][-1]["reasoning_effort"] == "high"

    # 빈 값이면 아예 보내지 않는다 (비추론 모델은 이 파라미터를 거부할 수 있음)
    asyncio.run(_provider(handler, reasoning_effort="").complete_json("s", "u"))
    assert "reasoning_effort" not in seen["bodies"][-1]


def test_custom_base_url():
    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://proxy.internal/v1/chat/completions"
        return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}]})

    asyncio.run(_provider(handler, base_url="https://proxy.internal/v1/").complete_json("s", "u"))


def test_api_error_includes_body():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": "Incorrect API key provided"})

    with pytest.raises(RuntimeError) as e:
        asyncio.run(_provider(handler).complete_json("s", "u"))
    assert "401" in str(e.value)
    assert "Incorrect API key" in str(e.value)


def test_unexpected_response_shape():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"unexpected": True})

    with pytest.raises(RuntimeError) as e:
        asyncio.run(_provider(handler).complete_json("s", "u"))
    assert "응답 형식" in str(e.value)


def test_null_content_falls_back_to_empty_json():
    """content가 null이어도 파서가 죽지 않도록 '{}'로 회복한다."""
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": None}}]})

    assert asyncio.run(_provider(handler).complete_json("s", "u")) == "{}"


def test_missing_key_and_model_are_rejected_early():
    with pytest.raises(RuntimeError, match="XAI_API_KEY"):
        GrokProvider("", "grok-4.6")
    with pytest.raises(RuntimeError, match="LLM_MODEL"):
        GrokProvider("test-key", "")


def test_factory_builds_grok_provider():
    for name in ("grok", "xai", "GROK"):
        p = create_provider(Settings(
            llm_provider=name, llm_model="grok-4.6",
            xai_api_key="test-key", llm_max_tokens=256,
        ))
        assert p.name == "grok"
        assert p.model == "grok-4.6"
        assert p._max_tokens == 256


def test_factory_rejects_unknown_provider():
    with pytest.raises(ValueError, match="알 수 없는 LLM_PROVIDER"):
        create_provider(Settings(llm_provider="bard", llm_model="x"))
