"""서버 설정 — 환경변수(.env) 기반."""
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # LLM
    llm_provider: str = "mock"          # mock | anthropic | openai
    llm_model: str = ""                 # 공급자 확정 시 기입 (미정 유지)
    anthropic_api_key: str = ""
    openai_api_key: str = ""

    # RAG
    chroma_dir: str = "./.chroma"
    knowledge_dir: str = "./knowledge"
    embedding_model: str = ""           # 빈 값이면 Chroma 기본 임베딩
    rag_top_k: int = 4

    # 세션
    context_window_utterances: int = 30

    # 위험도가 이 값 이상이면 assessment에 전화중단 플래그(call_interrupt) 활성화
    call_interrupt_threshold: int = 90


@lru_cache
def get_settings() -> Settings:
    return Settings()
