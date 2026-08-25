"""RAG 검색 — ① 위험도 판단 기준 ② 단계별 대응 가이드라인 ③ 예외 가드레일 기준."""
from __future__ import annotations

from dataclasses import dataclass

from ..config import Settings
from .store import (
    COLLECTION_CRITERIA,
    COLLECTION_EXCEPTIONS,
    COLLECTION_GUIDELINES,
    VectorStore,
)


@dataclass
class RetrievedChunk:
    collection: str
    doc_id: str
    text: str


class Retriever:
    def __init__(self, settings: Settings, store: VectorStore):
        self._settings = settings
        self._store = store

    def _query(self, coll_name: str, query: str, where: dict | None = None) -> list[RetrievedChunk]:
        coll = self._store.collection(coll_name)
        if coll.count() == 0:
            return []
        n = min(self._settings.rag_top_k, coll.count())
        kwargs = {"query_texts": [query], "n_results": n}
        if where:
            kwargs["where"] = where
        res = coll.query(**kwargs)
        out = []
        for doc_id, doc in zip(res["ids"][0], res["documents"][0]):
            out.append(RetrievedChunk(coll_name, doc_id, doc))
        return out

    def search_criteria(self, context_text: str) -> list[RetrievedChunk]:
        """대화 맥락으로 위험도 판단 기준 가이드 검색."""
        return self._query(COLLECTION_CRITERIA, context_text)

    def search_guidelines(self, context_text: str, level: int | None = None) -> list[RetrievedChunk]:
        """판단된 단계로 필터해 대응 가이드라인 검색. 필터 결과가 없으면 전체 검색으로 폴백."""
        if level is not None:
            hits = self._query(COLLECTION_GUIDELINES, context_text, where={"level": level})
            if hits:
                return hits
        return self._query(COLLECTION_GUIDELINES, context_text)

    def search_exceptions(self, context_text: str) -> list[RetrievedChunk]:
        """대화 맥락으로 예외 가드레일 판정 기준 검색.

        예외 판정은 위험도 판단보다 앞서 이뤄져야 하므로(기획서 예외 가드레일 항목),
        1단 검색과 함께 매 평가에서 조회한다.
        """
        return self._query(COLLECTION_EXCEPTIONS, context_text)
