"""OpenAI 공급자 테스트 — httpx MockTransport로 실제 API 호출 없이 검증.

GPT-5.x는 추론 모델이라 max_tokens를 거부하고, reasoning_effort를 켜두면
추론 토큰이 출력 한도를 잠식해 본문이 비어 돌아온다. 요청 형태를 고정해 둔다.
"""
import asyncio
import json

import httpx
import pytest

from app.config import Settings
from app.llm.factory import create_provider
from app.llm.openai_provider import OpenAIProvider


def _provider(handler, **kw):
    return OpenAIProvider("test-key", "gpt-5.6-luna", 400,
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
    assert seen["url"] == "https://api.openai.com/v1/chat/completions"
    assert seen["auth"] == "Bearer test-key"

    body = seen["body"]
    assert body["model"] == "gpt-5.6-luna"
    # 추론 모델은 max_tokens를 거부한다 — max_completion_tokens여야 한다
    assert body["max_completion_tokens"] == 400
    assert "max_tokens" not in body
    # 추론 토큰이 출력 한도를 잠식하지 않도록 기본은 none
    assert body["reasoning_effort"] == "none"
    assert body["response_format"] == {"type": "json_object"}
    assert [m["role"] for m in body["messages"]] == ["system", "user"]


def test_reasoning_effort_is_configurable_and_omittable():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.setdefault("bodies", []).append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}]})

    asyncio.run(_provider(handler, reasoning_effort="low").complete_json("s", "u"))
    assert seen["bodies"][-1]["reasoning_effort"] == "low"

    asyncio.run(_provider(handler, reasoning_effort="").complete_json("s", "u"))
    assert "reasoning_effort" not in seen["bodies"][-1]


def test_custom_base_url():
    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://azure.example/v1/chat/completions"
        return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}]})

    asyncio.run(_provider(handler, base_url="https://azure.example/v1/").complete_json("s", "u"))


def test_api_error_includes_body():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"error": {"message": "Unsupported parameter: max_tokens"}})

    with pytest.raises(RuntimeError) as e:
        asyncio.run(_provider(handler).complete_json("s", "u"))
    assert "400" in str(e.value)
    assert "max_tokens" in str(e.value)


def test_unexpected_response_shape():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"unexpected": True})

    with pytest.raises(RuntimeError, match="응답 형식"):
        asyncio.run(_provider(handler).complete_json("s", "u"))


def test_null_content_falls_back_to_empty_json():
    """추론이 출력 한도를 다 써서 content가 비어도 파서가 죽지 않아야 한다."""
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": None}}]})

    assert asyncio.run(_provider(handler).complete_json("s", "u")) == "{}"


def test_missing_key_and_model_are_rejected_early():
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        OpenAIProvider("", "gpt-5.6-luna")
    with pytest.raises(RuntimeError, match="LLM_MODEL"):
        OpenAIProvider("test-key", "")


def test_factory_builds_openai_provider():
    p = create_provider(Settings(
        llm_provider="openai", llm_model="gpt-5.6-luna",
        openai_api_key="test-key", llm_max_tokens=256,
        openai_reasoning_effort="minimal",
    ))
    assert p.name == "openai"
    assert p.model == "gpt-5.6-luna"
    assert p._max_tokens == 256
    assert p._reasoning_effort == "minimal"
