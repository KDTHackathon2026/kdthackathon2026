"""knowledge/*.md → 섹션 단위 청크로 분할해 Chroma에 인제스트."""
from __future__ import annotations

import re
from pathlib import Path

from ..config import Settings
from .store import (
    COLLECTION_CRITERIA,
    COLLECTION_EXCEPTIONS,
    COLLECTION_GUIDELINES,
    VectorStore,
)

_FILES = {
    COLLECTION_CRITERIA: "risk_criteria.md",
    COLLECTION_GUIDELINES: "response_guidelines.md",
    COLLECTION_EXCEPTIONS: "exception_rules.md",
}

_LEVEL_TAGS = {"정상": 0, "주의": 1, "경고": 2, "위험": 3}


def _split_sections(text: str) -> list[tuple[str, str]]:
    """(제목, 본문) 목록으로 분할. ##/### 헤더 기준."""
    parts = re.split(r"^(#{2,3}\s+.+)$", text, flags=re.MULTILINE)
    sections: list[tuple[str, str]] = []
    # parts[0]은 헤더 이전 서문 — 내용이 있으면 포함
    if parts[0].strip():
        sections.append(("서문", parts[0].strip()))
    for i in range(1, len(parts) - 1, 2):
        title = parts[i].lstrip("# ").strip()
        body = parts[i + 1].strip()
        if body:
            sections.append((title, body))
    return sections


def _level_of(title: str, body: str) -> int | None:
    for name, idx in _LEVEL_TAGS.items():
        if name in title:
            return idx
    return None


def ingest_all(settings: Settings, store: VectorStore) -> dict[str, int]:
    """지식문서 3종을 재인제스트하고 컬렉션별 청크 수를 반환."""
    counts: dict[str, int] = {}
    kdir = Path(settings.knowledge_dir)
    for coll_name, fname in _FILES.items():
        path = kdir / fname
        if not path.exists():
            counts[coll_name] = 0
            continue
        sections = _split_sections(path.read_text(encoding="utf-8"))
        coll = store.reset_collection(coll_name)
        ids, docs, metas = [], [], []
        for i, (title, body) in enumerate(sections):
            ids.append(f"{coll_name[:2]}-{i:02d}")
            docs.append(f"{title}\n{body}")
            meta = {"title": title, "source": fname}
            lv = _level_of(title, body)
            if lv is not None:
                meta["level"] = lv
            metas.append(meta)
        if ids:
            coll.add(ids=ids, documents=docs, metadatas=metas)
        counts[coll_name] = len(ids)
    return counts
