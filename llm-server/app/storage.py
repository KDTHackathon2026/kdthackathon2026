"""통화 기록 영속화 — SQLite.

두 가지 역할을 한다.
1. 통화 종료 후에도 남는 기록 (사후 분석·관리자 조회·증빙)
2. 프로세스 재시작·재연결 시 세션 맥락 복원 소스

설계 원칙: **저장 실패가 보호 동작을 막지 않는다.** 모든 쓰기는 호출 측에서
예외를 삼키고 로그만 남긴다(ws.py 참조). 저장은 보조 경로다.

동시성: 단일 커넥션 + 락을 두고, 모든 접근을 asyncio.to_thread로 감싸
이벤트 루프를 막지 않는다. 해커톤 규모(통화 수십 건)에서는 충분하다.
"""
from __future__ import annotations

import asyncio
import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

from .masking import mask_pii
from .schemas import Assessment, Emotion, LocalRisk, Toxicity, Utterance

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    session_id      TEXT PRIMARY KEY,
    agent_id        TEXT,
    started_at      TEXT,
    ended_at        TEXT,
    last_seen_at    TEXT,
    utterance_count INTEGER DEFAULT 0,
    max_score       INTEGER DEFAULT 0,
    max_level       INTEGER DEFAULT 0,
    interrupted     INTEGER DEFAULT 0
);

-- (session_id, seq)가 기본키 → 재연결 시 클라이언트가 최근 발화를 재전송해도
-- 중복 행이 생기지 않는다(멱등).
CREATE TABLE IF NOT EXISTS utterances (
    session_id   TEXT NOT NULL,
    seq          INTEGER NOT NULL,
    speaker      TEXT,
    text         TEXT,
    is_toxic     INTEGER,
    tox_score    REAL,
    hard_cats    TEXT,
    rms_spike    INTEGER,
    speech_rate  REAL,
    interruption INTEGER,
    local_score  REAL,
    local_level  INTEGER,
    created_at   TEXT,
    PRIMARY KEY (session_id, seq)
);

CREATE TABLE IF NOT EXISTS assessments (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id    TEXT NOT NULL,
    request_id    TEXT,
    utterance_seq INTEGER,
    reason        TEXT,
    score         INTEGER,
    level         INTEGER,
    level_name    TEXT,
    call_interrupt INTEGER,
    rationale     TEXT,
    approach      TEXT,
    script_lines  TEXT,
    refs_json     TEXT,
    provider      TEXT,
    model         TEXT,
    latency_ms    INTEGER,
    prompt_version TEXT,
    verification  TEXT,
    guardrail_exempt   INTEGER DEFAULT 0,
    guardrail_category TEXT,
    guardrail_reason   TEXT,
    guardrail_route    TEXT,
    evidence_json      TEXT,
    breakdown_json     TEXT,
    created_at    TEXT
);

CREATE INDEX IF NOT EXISTS idx_assess_session ON assessments(session_id, id);
CREATE INDEX IF NOT EXISTS idx_sessions_seen  ON sessions(last_seen_at DESC);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class Storage:
    def __init__(self, db_path: str):
        self.path = db_path
        parent = Path(db_path).parent
        if str(parent) not in ("", "."):
            parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.executescript(SCHEMA)
            self._migrate()
            self._conn.commit()

    def _migrate(self) -> None:
        """이전 버전 DB에 새 컬럼을 덧붙인다 (SQLite에는 ADD COLUMN IF NOT EXISTS가 없다).

        해커톤 중 스키마가 늘어나도 기존 .data/voiceguard.db를 지우지 않고 이어 쓰기 위한
        장치다. 컬럼 추가만 다루며, 타입 변경·삭제는 다루지 않는다.
        """
        existing = {r["name"] for r in self._conn.execute("PRAGMA table_info(assessments)")}
        for col, ddl in (
            ("prompt_version", "TEXT"),
            ("verification", "TEXT"),
            ("guardrail_exempt", "INTEGER DEFAULT 0"),
            ("guardrail_category", "TEXT"),
            ("guardrail_reason", "TEXT"),
            ("guardrail_route", "TEXT"),
            ("evidence_json", "TEXT"),
            ("breakdown_json", "TEXT"),
        ):
            if col not in existing:
                self._conn.execute(f"ALTER TABLE assessments ADD COLUMN {col} {ddl}")

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ── 동기 구현 (to_thread로 감싸 호출) ──────────────────────────

    def _open_session(self, session_id: str, agent_id: str, started_at: str) -> None:
        with self._lock:
            self._conn.execute(
                """INSERT INTO sessions (session_id, agent_id, started_at, last_seen_at)
                   VALUES (?, ?, ?, ?)
                   ON CONFLICT(session_id) DO UPDATE SET
                     agent_id=excluded.agent_id, last_seen_at=excluded.last_seen_at,
                     ended_at=NULL""",
                (session_id, agent_id, started_at or _now(), _now()),
            )
            self._conn.commit()

    def _save_utterance(self, session_id: str, u: Utterance) -> None:
        with self._lock:
            self._conn.execute(
                """INSERT INTO utterances
                   (session_id, seq, speaker, text, is_toxic, tox_score, hard_cats,
                    rms_spike, speech_rate, interruption, local_score, local_level, created_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
                   ON CONFLICT(session_id, seq) DO UPDATE SET
                     speaker=excluded.speaker, text=excluded.text,
                     is_toxic=excluded.is_toxic, tox_score=excluded.tox_score,
                     hard_cats=excluded.hard_cats, rms_spike=excluded.rms_spike,
                     speech_rate=excluded.speech_rate, interruption=excluded.interruption,
                     local_score=excluded.local_score, local_level=excluded.local_level""",
                (
                    # 저장 경로에서만 마스킹한다 — 실시간 판정용 메모리 맥락은 원문을 유지.
                    session_id, u.seq, u.speaker, mask_pii(u.text),
                    int(u.toxicity.is_toxic), u.toxicity.score,
                    json.dumps(u.toxicity.hard_categories, ensure_ascii=False),
                    None if u.emotion.rms_spike is None else int(u.emotion.rms_spike),
                    u.emotion.speech_rate_sps,
                    None if u.emotion.interruption is None else int(u.emotion.interruption),
                    u.local_risk.score, u.local_risk.level, _now(),
                ),
            )
            self._conn.execute(
                """UPDATE sessions SET
                     last_seen_at = ?,
                     utterance_count = (SELECT COUNT(*) FROM utterances WHERE session_id = ?)
                   WHERE session_id = ?""",
                (_now(), session_id, session_id),
            )
            self._conn.commit()

    def _save_assessment(self, session_id: str, reason: str, a: Assessment) -> None:
        with self._lock:
            self._conn.execute(
                """INSERT INTO assessments
                   (session_id, request_id, utterance_seq, reason, score, level, level_name,
                    call_interrupt, rationale, approach, script_lines, refs_json,
                    provider, model, latency_ms, prompt_version, verification,
                    guardrail_exempt, guardrail_category, guardrail_reason, guardrail_route,
                    evidence_json, breakdown_json, created_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    session_id, a.request_id, a.utterance_seq, reason,
                    a.risk.score, a.risk.level, a.risk.level_name, int(a.risk.call_interrupt),
                    # 판정 텍스트에도 원문 인용이 섞인다. 특히 evidence_spans.quote는
                    # 전사를 그대로 옮긴 것이므로(프롬프트가 그렇게 지시한다) 마스킹하지
                    # 않으면 발화는 가려도 근거 인용에 번호가 그대로 남는다.
                    mask_pii(a.rationale), mask_pii(a.response_script.approach),
                    json.dumps([mask_pii(x) for x in a.response_script.lines],
                               ensure_ascii=False),
                    json.dumps([r.model_dump() for r in a.references], ensure_ascii=False),
                    a.llm.provider, a.llm.model, a.llm.latency_ms,
                    a.llm.prompt_version, a.llm.verification,
                    int(a.guardrail.exempt), a.guardrail.category,
                    a.guardrail.reason, a.guardrail.route_to,
                    json.dumps([{**e.model_dump(), "quote": mask_pii(e.quote)}
                                for e in a.evidence_spans], ensure_ascii=False),
                    json.dumps(a.signal_breakdown.model_dump(), ensure_ascii=False),
                    _now(),
                ),
            )
            self._conn.execute(
                """UPDATE sessions SET
                     last_seen_at = ?,
                     max_score = MAX(max_score, ?),
                     max_level = MAX(max_level, ?),
                     interrupted = MAX(interrupted, ?)
                   WHERE session_id = ?""",
                (_now(), a.risk.score, a.risk.level, int(a.risk.call_interrupt), session_id),
            )
            self._conn.commit()

    def _close_session(self, session_id: str, ended_at: str) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE sessions SET ended_at = ?, last_seen_at = ? WHERE session_id = ?",
                (ended_at or _now(), _now(), session_id),
            )
            self._conn.commit()

    def _load_utterances(self, session_id: str, limit: int) -> list[Utterance]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM utterances WHERE session_id = ? ORDER BY seq DESC LIMIT ?",
                (session_id, limit),
            ).fetchall()
        out: list[Utterance] = []
        for r in reversed(rows):          # seq 오름차순으로 되돌린다
            out.append(Utterance(
                type="utterance", seq=r["seq"], speaker=r["speaker"], text=r["text"],
                toxicity=Toxicity(
                    is_toxic=bool(r["is_toxic"]), score=r["tox_score"] or 0.0,
                    hard_categories=json.loads(r["hard_cats"] or "[]"),
                ),
                emotion=Emotion(
                    rms_spike=None if r["rms_spike"] is None else bool(r["rms_spike"]),
                    speech_rate_sps=r["speech_rate"],
                    interruption=None if r["interruption"] is None else bool(r["interruption"]),
                ),
                local_risk=LocalRisk(score=r["local_score"] or 0.0, level=r["local_level"] or 0),
            ))
        return out

    def _last_level(self, session_id: str) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT level FROM assessments WHERE session_id = ? ORDER BY id DESC LIMIT 1",
                (session_id,),
            ).fetchone()
        return int(row["level"]) if row else 0

    def _get_summary(self, session_id: str) -> dict | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
        return dict(row) if row else None

    def _list_sessions(self, limit: int) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                """SELECT s.*, (SELECT COUNT(*) FROM assessments a WHERE a.session_id = s.session_id)
                          AS assessment_count
                   FROM sessions s ORDER BY s.last_seen_at DESC LIMIT ?""",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def _get_session(self, session_id: str) -> dict | None:
        with self._lock:
            s = self._conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
            if s is None:
                return None
            utts = self._conn.execute(
                "SELECT * FROM utterances WHERE session_id = ? ORDER BY seq", (session_id,)
            ).fetchall()
            assess = self._conn.execute(
                "SELECT * FROM assessments WHERE session_id = ? ORDER BY id", (session_id,)
            ).fetchall()
        return {
            "session": dict(s),
            "utterances": [dict(u) for u in utts],
            "assessments": [
                {**dict(a),
                 "script_lines": json.loads(a["script_lines"] or "[]"),
                 "references": json.loads(a["refs_json"] or "[]"),
                 "evidence_spans": json.loads(a["evidence_json"] or "[]"),
                 "signal_breakdown": json.loads(a["breakdown_json"] or "{}")}
                for a in assess
            ],
        }

    # ── 비동기 래퍼 ────────────────────────────────────────────

    async def open_session(self, session_id: str, agent_id: str, started_at: str) -> None:
        await asyncio.to_thread(self._open_session, session_id, agent_id, started_at)

    async def save_utterance(self, session_id: str, u: Utterance) -> None:
        await asyncio.to_thread(self._save_utterance, session_id, u)

    async def save_assessment(self, session_id: str, reason: str, a: Assessment) -> None:
        await asyncio.to_thread(self._save_assessment, session_id, reason, a)

    async def close_session(self, session_id: str, ended_at: str = "") -> None:
        await asyncio.to_thread(self._close_session, session_id, ended_at)

    async def load_utterances(self, session_id: str, limit: int) -> list[Utterance]:
        return await asyncio.to_thread(self._load_utterances, session_id, limit)

    async def last_level(self, session_id: str) -> int:
        return await asyncio.to_thread(self._last_level, session_id)

    async def get_summary(self, session_id: str) -> dict | None:
        return await asyncio.to_thread(self._get_summary, session_id)

    async def list_sessions(self, limit: int = 50) -> list[dict]:
        return await asyncio.to_thread(self._list_sessions, limit)

    async def get_session(self, session_id: str) -> dict | None:
        return await asyncio.to_thread(self._get_session, session_id)
