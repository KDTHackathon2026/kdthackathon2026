"""증거 패키지 — 통화 1건의 조치 이력을 검증 가능한 한 벌로 조립한다.

기획서가 구매 명목의 핵심으로 내세운 *"산업안전보건법 제41조 이행 + 보호조치 이행 증빙
자동화"*의 구현부다. 통화가 끝나면 전사·판정·조치가 타임라인 한 줄로 정렬되고,
정규화 JSON의 SHA-256이 함께 실린다.

무엇이 들어가고 무엇이 안 들어가는가
------------------------------------
- 들어감: 전사(마스킹 적용) · 로컬 판정 신호 · 서버 판정과 근거 · RAG 근거 · 조치 이력
- 안 들어감: **원본 음성.** 기획서 4.1절대로 녹취는 접근 권한이 분리된 별도 아카이브의
  책임이며, 이 패키지는 `session_id`를 연결 키로만 남긴다.

evidence_hash는 **대조값**이다. 타임라인을 키 정렬·공백 없는 JSON으로 정규화한 뒤
해싱하므로 같은 기록에서는 항상 같은 값이 나온다. 생성 시점에 받아 둔 값과 나중에
다시 뽑은 값을 맞춰 보면 기록이 바뀌었는지 알 수 있다.

키 없는 해시이므로 **서명이 아니다.** DB를 고친 뒤 다시 조회하면 그에 맞는 새 해시가
나온다. 제3자에게 위·변조 없음을 증명하려면 서명키나 외부 타임스탬프가 필요하며,
그건 상용화 단계의 과제다. 리포트 문구도 이 수준에 맞춰 적었다.
"""
from __future__ import annotations

import hashlib
import html
import json
from typing import Any

# 산업안전보건법 제41조 — 고객의 폭언 등으로 인한 건강장해 예방조치 등
LEGAL_BASIS = [
    "산업안전보건법 제41조 제1항 — 고객응대근로자 건강장해 예방조치",
    "산업안전보건법 제41조 제2항 — 건강장해 발생·우려 시 업무의 일시적 중단·전환 등 조치",
]

_LEVEL_NAME = {0: "정상", 1: "주의", 2: "경고", 3: "위험"}


def _fmt_ts(v) -> str:
    """ISO 8601 → 'YYYY-MM-DD HH:MM' (리포트 표시용). 파싱 실패 시 원문 유지."""
    if not v:
        return ""
    try:
        from datetime import datetime
        return datetime.fromisoformat(str(v)).strftime("%Y-%m-%d %H:%M")
    except (ValueError, TypeError):
        return str(v)


def _canonical_hash(payload: dict[str, Any]) -> str:
    blob = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(blob.encode("utf-8")).hexdigest()


def build_package(record: dict) -> dict:
    """storage.get_session() 결과 → 증거 패키지.

    record 형식: {"session": {...}, "utterances": [...], "assessments": [...]}
    """
    sess = record["session"]
    utts = record["utterances"]
    assessments = record["assessments"]

    timeline: list[dict] = []
    for u in utts:
        flags = []
        if u.get("is_toxic"):
            cats = json.loads(u.get("hard_cats") or "[]") if isinstance(
                u.get("hard_cats"), str) else (u.get("hard_cats") or [])
            flags.append({"kind": "toxicity", "score": u.get("tox_score"),
                          "hard_categories": cats})
        if u.get("rms_spike"):
            flags.append({"kind": "rms_spike"})
        if u.get("interruption"):
            flags.append({"kind": "interruption"})
        timeline.append({
            "kind": "utterance",
            "seq": u["seq"],
            "speaker": u.get("speaker"),
            "text": u.get("text"),          # 저장 시점에 마스킹된 텍스트
            "local_risk": {"score": u.get("local_score"), "level": u.get("local_level")},
            "signals": flags,
            "at": u.get("created_at"),
        })

    peak = {"score": 0, "level": 0, "at": None}
    for a in assessments:
        entry = {
            "kind": "assessment",
            "seq": a.get("utterance_seq"),
            "reason": a.get("reason"),
            "score": a.get("score"),
            "level": a.get("level"),
            "level_name": a.get("level_name"),
            "call_interrupt": bool(a.get("call_interrupt")),
            "guardrail": {
                "exempt": bool(a.get("guardrail_exempt")),
                "category": a.get("guardrail_category") or "none",
                "reason": a.get("guardrail_reason") or "",
                "route_to": a.get("guardrail_route"),
            },
            "rationale": a.get("rationale"),
            "approach": a.get("approach"),
            "script_lines": a.get("script_lines") or [],
            "references": a.get("references") or [],
            "llm": {"provider": a.get("provider"), "model": a.get("model"),
                    "latency_ms": a.get("latency_ms"),
                    "prompt_version": a.get("prompt_version"),
                    "verification": a.get("verification")},
            "at": a.get("created_at"),
        }
        timeline.append(entry)
        if (a.get("score") or 0) > peak["score"]:
            peak = {"score": a.get("score"), "level": a.get("level"), "at": a.get("created_at")}
        if a.get("call_interrupt"):
            timeline.append({
                "kind": "protocol",
                "action": "call_interrupt",
                "detail": "전화중단 플래그 활성 — 상담사 분리·고객 홀드·관리자 라우팅 개시",
                "seq": a.get("utterance_seq"),
                "at": a.get("created_at"),
            })

    timeline.sort(key=lambda e: (str(e.get("at") or ""), e.get("seq") or 0))

    core = {
        "session_id": sess["session_id"],
        "agent_id": sess.get("agent_id"),
        "started_at": sess.get("started_at"),
        "ended_at": sess.get("ended_at"),
        "utterance_count": sess.get("utterance_count"),
        "assessment_count": len(assessments),
        "peak_risk": peak,
        "interrupted": bool(sess.get("interrupted")),
        "timeline": timeline,
    }
    return {
        **core,
        "legal_basis": LEGAL_BASIS,
        "pii_masking": "applied",
        "audio_archive": {
            "included": False,
            "note": "원본 음성은 접근 권한이 분리된 별도 아카이브가 보관한다. "
                    "이 패키지는 session_id를 연결 키로만 포함한다.",
        },
        "evidence_hash": _canonical_hash(core),
    }


# ── 인쇄 가능한 리포트 ────────────────────────────────────────────

_CSS = """
:root{--fg:#1a1a1a;--muted:#6b7280;--line:#e5e7eb;--bg:#fff;
--l0:#16a34a;--l1:#ca8a04;--l2:#ea580c;--l3:#dc2626;--ex:#2563eb}
*{box-sizing:border-box}
body{font-family:-apple-system,'Apple SD Gothic Neo','Malgun Gothic',sans-serif;
color:var(--fg);background:var(--bg);margin:0;padding:32px;line-height:1.6;font-size:14px}
.wrap{max-width:860px;margin:0 auto}
h1{font-size:20px;margin:0 0 4px}
.sub{color:var(--muted);font-size:13px;margin-bottom:20px}
.meta{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));
gap:10px;border:1px solid var(--line);border-radius:8px;padding:14px;margin-bottom:20px}
.meta div span{display:block;color:var(--muted);font-size:11px;letter-spacing:.02em}
.meta div b{font-size:15px;font-weight:600;white-space:nowrap}
h2{font-size:15px;margin:26px 0 10px;padding-bottom:6px;border-bottom:1px solid var(--line)}
.ev{border-left:3px solid var(--line);padding:8px 0 8px 14px;margin-bottom:10px}
.ev.assessment{border-left-color:var(--l2);background:#fafafa}
.ev.protocol{border-left-color:var(--l3);background:#fef2f2}
.ev.guard{border-left-color:var(--ex);background:#eff6ff}
.who{font-weight:600;font-size:12px;color:var(--muted)}
.txt{margin:2px 0}
.tag{display:inline-block;font-size:11px;padding:1px 7px;border-radius:99px;
background:#f3f4f6;color:var(--muted);margin-right:4px}
.lv0{color:var(--l0)}.lv1{color:var(--l1)}.lv2{color:var(--l2)}.lv3{color:var(--l3)}
.small{font-size:12px;color:var(--muted)}
ul{margin:4px 0;padding-left:18px}
.hash{font-family:ui-monospace,Menlo,monospace;font-size:11px;word-break:break-all;
background:#f9fafb;border:1px solid var(--line);border-radius:6px;padding:10px}
footer{margin-top:28px;padding-top:14px;border-top:1px solid var(--line);
color:var(--muted);font-size:12px}
@media print{body{padding:0}.ev{break-inside:avoid}}
"""


def _esc(v) -> str:
    return html.escape(str(v if v is not None else ""))


def render_html(pkg: dict) -> str:
    """증거 패키지 → 인쇄 가능한 한 장짜리 리포트."""
    peak = pkg.get("peak_risk") or {}
    peak_lv = peak.get("level") or 0
    rows: list[str] = []

    for e in pkg["timeline"]:
        kind = e.get("kind")
        if kind == "utterance":
            who = "고객" if e.get("speaker") == "customer" else "상담사"
            # hard_categories는 클라이언트가 보낸 문자열 배열이다 — 반드시 이스케이프한다.
            tags = "".join(
                f'<span class="tag">{_esc(s["kind"])}'
                + (f' {_esc(",".join(str(x) for x in s.get("hard_categories") or []))}'
                   if s.get("hard_categories") else "")
                + "</span>"
                for s in e.get("signals") or []
            )
            lr = e.get("local_risk") or {}
            rows.append(
                f'<div class="ev"><div class="who">#{_esc(e["seq"])} {who}'
                f' <span class="small">· 로컬 {_esc(lr.get("score"))}점</span></div>'
                f'<div class="txt">{_esc(e.get("text"))}</div>{tags}</div>'
            )
        elif kind == "assessment":
            lv = e.get("level") or 0
            g = e.get("guardrail") or {}
            guard_html = ""
            if g.get("exempt"):
                guard_html = (
                    f'<div class="ev guard"><b>예외 가드레일 적용</b> '
                    f'<span class="tag">{_esc(g.get("category"))}</span>'
                    f'<div class="small">{_esc(g.get("reason"))}'
                    + (f' · 우회: {_esc(g.get("route_to"))}' if g.get("route_to") else "")
                    + "</div></div>"
                )
            refs = ", ".join(
                f'{r.get("collection")}/{r.get("doc_id")}' for r in (e.get("references") or [])
            )
            lines = "".join(f"<li>{_esc(x)}</li>" for x in (e.get("script_lines") or []))
            llm = e.get("llm") or {}
            rows.append(
                guard_html
                + f'<div class="ev assessment"><div class="who">서버 심층 판정 '
                f'<span class="small">· 트리거 {_esc(e.get("reason"))} · 발화 #{_esc(e.get("seq"))}</span></div>'
                f'<div class="txt"><b class="lv{lv}">{_esc(e.get("score"))}점 · '
                f'{_esc(e.get("level_name") or _LEVEL_NAME.get(lv))}</b></div>'
                f'<div class="small">{_esc(e.get("rationale"))}</div>'
                f'<div class="small"><b>대응 방침</b> {_esc(e.get("approach"))}</div>'
                f"<ul>{lines}</ul>"
                f'<div class="small">RAG 근거: {_esc(refs) or "(없음)"} · '
                f'{_esc(llm.get("provider"))}/{_esc(llm.get("model"))} '
                f'{_esc(llm.get("latency_ms"))}ms · prompt {_esc(llm.get("prompt_version"))}</div></div>'
            )
        elif kind == "protocol":
            rows.append(
                f'<div class="ev protocol"><div class="who">프로토콜 실행</div>'
                f'<div class="txt"><b>{_esc(e.get("action"))}</b></div>'
                f'<div class="small">{_esc(e.get("detail"))}</div></div>'
            )

    legal = "".join(f"<li>{_esc(x)}</li>" for x in pkg.get("legal_basis") or [])
    return f"""<!doctype html><html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>보이스가드 증거 패키지 · {_esc(pkg["session_id"])}</title>
<style>{_CSS}</style></head><body><div class="wrap">
<h1>보이스가드 증거 패키지</h1>
<div class="sub">통화 세션 {_esc(pkg["session_id"])} · 상담사 {_esc(pkg.get("agent_id") or "-")}</div>
<div class="meta">
<div><span>통화 시작</span><b>{_esc(_fmt_ts(pkg.get("started_at")))}</b></div>
<div><span>통화 종료</span><b>{_esc(_fmt_ts(pkg.get("ended_at")) or "진행 중")}</b></div>
<div><span>발화 수</span><b>{_esc(pkg.get("utterance_count"))}</b></div>
<div><span>심층 판정</span><b>{_esc(pkg.get("assessment_count"))}회</b></div>
<div><span>최고 위험도</span><b class="lv{peak_lv}">{_esc(peak.get("score"))}점 · {_esc(_LEVEL_NAME.get(peak_lv))}</b></div>
<div><span>프로토콜 실행</span><b>{"예" if pkg.get("interrupted") else "아니오"}</b></div>
</div>
<h2>조치 타임라인</h2>
{"".join(rows) or '<div class="small">기록 없음</div>'}
<h2>법적 근거</h2><ul class="small">{legal}</ul>
<h2>무결성</h2>
<div class="hash">{_esc(pkg.get("evidence_hash"))}</div>
<div class="small" style="margin-top:6px">타임라인을 키 정렬·공백 없는 JSON으로 정규화한 뒤 SHA-256으로 계산한 <b>대조값</b>입니다. 생성 시점에 받아 둔 값과 맞춰 보면 기록이 바뀌었는지 확인할 수 있습니다. 키 없는 해시이므로 제3자에 대한 위·변조 증명(전자서명)은 아닙니다.</div>
<footer>전사 텍스트의 전화번호·계좌번호 등 개인정보는 저장 시점에 마스킹되었습니다.
원본 음성은 이 패키지에 포함되지 않으며, 접근 권한이 분리된 별도 아카이브가 보관합니다.</footer>
</div></body></html>"""
