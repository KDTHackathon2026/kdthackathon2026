"""LLM_PROVIDER 환경변수로 공급자 선택."""
from __future__ import annotations

from ..config import Settings
from .base import LLMProvider
from .mock import MockProvider


def create_provider(settings: Settings) -> LLMProvider:
    p = settings.llm_provider.lower()
    if p == "mock":
        return MockProvider()
    if p == "anthropic":
        from .anthropic_provider import AnthropicProvider

        return AnthropicProvider(
            settings.anthropic_api_key, settings.llm_model, settings.llm_max_tokens
        )
    if p == "openai":
        from .openai_provider import OpenAIProvider

        return OpenAIProvider(
            settings.openai_api_key, settings.llm_model, settings.llm_max_tokens,
            base_url=settings.openai_base_url,
            reasoning_effort=settings.openai_reasoning_effort,
        )
    if p in ("grok", "xai"):
        from .grok_provider import GrokProvider

        return GrokProvider(
            settings.xai_api_key, settings.llm_model, settings.llm_max_tokens,
            base_url=settings.xai_base_url,
            reasoning_effort=settings.xai_reasoning_effort,
        )
    raise ValueError(f"알 수 없는 LLM_PROVIDER: {settings.llm_provider}")
