"""ChromaDB PersistentClient 래퍼 — 컬렉션 3종 관리.

임베딩 선택 순서:
1. EMBEDDING_MODEL 설정 시 → SentenceTransformer 모델
2. 미설정 시 → Chroma 기본 임베딩(all-MiniLM-L6-v2, 최초 1회 다운로드 필요)
3. 기본 임베딩 다운로드 불가(오프라인 등) → 해시 기반 폴백 임베딩 (경고 로그)
   폴백은 서버가 오프라인에서도 기동·동작하게 하기 위한 것으로, 검색 품질은 제한적이다.
"""
from __future__ import annotations

import hashlib
import logging
import math

import chromadb

from ..config import Settings

logger = logging.getLogger("voiceguard.rag")

COLLECTION_CRITERIA = "risk_criteria"
COLLECTION_GUIDELINES = "response_guidelines"
COLLECTION_EXCEPTIONS = "exception_rules"   # 예외 가드레일 판정 기준

_FALLBACK_DIM = 512


class HashingEmbeddingFunction(chromadb.EmbeddingFunction):
    """문자 n-gram 해싱 기반 오프라인 폴백 임베딩 (결정적, 다운로드 불필요)."""

    def __init__(self):
        pass

    def __call__(self, input):  # noqa: A002 - chroma 인터페이스 규약
        return [self._embed(t) for t in input]

    def embed_documents(self, input):  # noqa: A002
        return self(input)

    def embed_query(self, input):  # noqa: A002
        return self(input if isinstance(input, list) else [input])

    @staticmethod
    def is_legacy() -> bool:
        return False

    @staticmethod
    def build_from_config(config):
        return HashingEmbeddingFunction()

    def get_config(self):
        return {}

    @staticmethod
    def name() -> str:
        return "voiceguard-hashing-fallback"

    @staticmethod
    def _embed(text: str) -> list[float]:
        vec = [0.0] * _FALLBACK_DIM
        t = text.lower()
        for n in (2, 3):
            for i in range(max(0, len(t) - n + 1)):
                gram = t[i : i + n]
                h = int.from_bytes(hashlib.md5(gram.encode()).digest()[:4], "little")
                vec[h % _FALLBACK_DIM] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]


def _default_embedding_or_fallback():
    """Chroma 기본 임베딩을 시도하고, 모델 다운로드 실패 시 폴백을 쓴다."""
    try:
        from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

        fn = ONNXMiniLM_L6_V2()
        fn(["warmup"])  # 모델 다운로드·로드 검증
        return fn
    except Exception as e:
        logger.warning(
            "기본 임베딩 초기화 실패(%s) — 해시 기반 폴백 임베딩을 사용합니다. "
            "검색 품질이 제한되므로 온라인 환경 또는 EMBEDDING_MODEL 설정을 권장합니다.",
            e.__class__.__name__,
        )
        return HashingEmbeddingFunction()


class VectorStore:
    def __init__(self, settings: Settings):
        self._client = chromadb.PersistentClient(path=settings.chroma_dir)
        self._embedding_fn = self._build_embedding_fn(settings)

    @staticmethod
    def _build_embedding_fn(settings: Settings):
        if settings.embedding_model:
            from chromadb.utils.embedding_functions import (
                SentenceTransformerEmbeddingFunction,
            )

            return SentenceTransformerEmbeddingFunction(model_name=settings.embedding_model)
        return _default_embedding_or_fallback()

    def collection(self, name: str):
        return self._client.get_or_create_collection(
            name=name,
            metadata={"hnsw:space": "cosine"},
            embedding_function=self._embedding_fn,
        )

    def reset_collection(self, name: str):
        try:
            self._client.delete_collection(name)
        except Exception:
            pass
        return self.collection(name)
