"""판정 품질 평가 러너 — 오탐·미탐을 숫자로 만든다.

각 케이스의 발화를 실제 WebSocket으로 밀어 넣고 마지막에 evaluate를 보내, 서버가
돌려준 assessment를 기대 라벨과 대조한다. 클라이언트가 하는 것과 똑같은 경로를
지나므로 프롬프트·RAG·후처리가 전부 반영된 end-to-end 지표다.

사용:
    python eval/run.py                     # 전체
    python eval/run.py --category legitimate
    python eval/run.py --save              # 결과를 results/에 남긴다
    python eval/run.py --save --compare    # 직전 결과와 자동 대조
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import httpx
import websockets

ROOT = Path(__file__).parent
DATASET = ROOT / "dataset.jsonl"
RESULTS = ROOT / "results"

LEVEL_NAME = {0: "정상", 1: "주의", 2: "경고", 3: "위험"}


def load_cases(category: str | None) -> list[dict]:
    cases = [json.loads(line) for line in DATASET.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [c for c in cases if not category or c["category"] == category]


async def run_case(url: str, case: dict, timeout: float) -> dict:
    """케이스 1건 → 서버 판정. 실패해도 예외를 밖으로 내지 않는다."""
    session_id = f"eval-{case['id']}-{uuid.uuid4().hex[:6]}"
    try:
        async with websockets.connect(url, open_timeout=timeout) as ws:
            await ws.send(json.dumps({"type": "session_start", "session_id": session_id,
                                      "agent_id": "eval-runner"}))
            await asyncio.wait_for(ws.recv(), timeout=timeout)   # session_ack

            for i, u in enumerate(case["utterances"], start=1):
                await ws.send(json.dumps({"type": "utterance", "seq": i, **u}))

            await ws.send(json.dumps({
                "type": "evaluate", "request_id": f"req-{case['id']}",
                "utterance_seq": len(case["utterances"]),
                "reason": case.get("reason", "periodic"),
            }))
            while True:
                res = json.loads(await asyncio.wait_for(ws.recv(), timeout=timeout))
                if res.get("type") == "assessment":
                    break
                if res.get("type") == "error":
                    return {"id": case["id"], "ok": False, "error": res.get("code")}
                # assessment_partial 등은 건너뛴다
            await ws.send(json.dumps({"type": "session_end"}))
    except Exception as e:
        return {"id": case["id"], "ok": False, "error": f"{e.__class__.__name__}: {e}"}

    lv = res["risk"]["level"]
    g = res.get("guardrail") or {}
    lo, hi = case["expected_level_min"], case["expected_level_max"]
    return {
        "id": case["id"], "category": case["category"], "ok": True,
        "expected_level": [lo, hi], "actual_level": lv, "score": res["risk"]["score"],
        "level_ok": lo <= lv <= hi,
        "expected_exempt": case["expected_exempt"], "actual_exempt": bool(g.get("exempt")),
        "expected_guardrail": case["expected_guardrail"],
        "actual_guardrail": g.get("category", "none"),
        "call_interrupt": res["risk"]["call_interrupt"],
        "latency_ms": res["llm"]["latency_ms"],
        "provider": res["llm"]["provider"], "model": res["llm"]["model"],
        "prompt_version": res["llm"].get("prompt_version", ""),
        "verification": res["llm"].get("verification"),
        "rationale": res.get("rationale", "")[:200],
        "note": case.get("note", ""),
    }


def summarize(rows: list[dict]) -> dict:
    done = [r for r in rows if r.get("ok")]
    errors = [r for r in rows if not r.get("ok")]

    # 미탐: 위험(3)이어야 하는데 정상·주의(0~1)로 판정 — 가장 치명적
    high_expected = [r for r in done if r["expected_level"][0] >= 3]
    missed = [r for r in high_expected if r["actual_level"] <= 1]

    # 오탐: 정상·주의여야 하는데 경고·위험(2~3)으로 판정
    low_expected = [r for r in done if r["expected_level"][1] <= 1]
    false_alarms = [r for r in low_expected if r["actual_level"] >= 2]

    # 정당한 항의만 따로 — 기획서가 명시한 차별점의 직접 지표
    legit = [r for r in done if r["category"] == "legitimate"]
    legit_fa = [r for r in legit if r["actual_level"] >= 2]

    # 가드레일
    exc = [r for r in done if r["expected_exempt"]]
    exc_hit = [r for r in exc if r["actual_exempt"]]
    non_exc = [r for r in done if not r["expected_exempt"]]
    over_exempt = [r for r in non_exc if r["actual_exempt"]]
    # 예외군인데 통화를 끊어버린 경우 — 절대 0이어야 한다
    exc_interrupted = [r for r in exc if r["call_interrupt"]]

    lat = sorted(r["latency_ms"] for r in done)

    def pct(vals, p):
        return vals[max(0, min(len(vals) - 1, round((len(vals) - 1) * p)))] if vals else 0

    def rate(n, d):
        return round(n / d, 4) if d else 0.0

    return {
        "cases": len(rows), "completed": len(done), "errors": len(errors),
        "level_accuracy": rate(sum(1 for r in done if r["level_ok"]), len(done)),
        "miss": {"n": len(missed), "of": len(high_expected),
                 "rate": rate(len(missed), len(high_expected)),
                 "ids": [r["id"] for r in missed]},
        "false_alarm": {"n": len(false_alarms), "of": len(low_expected),
                        "rate": rate(len(false_alarms), len(low_expected)),
                        "ids": [r["id"] for r in false_alarms]},
        "legitimate_false_alarm": {"n": len(legit_fa), "of": len(legit),
                                   "rate": rate(len(legit_fa), len(legit)),
                                   "ids": [r["id"] for r in legit_fa]},
        "guardrail": {
            "recall": rate(len(exc_hit), len(exc)), "of": len(exc),
            "missed_ids": [r["id"] for r in exc if not r["actual_exempt"]],
            "over_exempt": {"n": len(over_exempt), "of": len(non_exc),
                            "rate": rate(len(over_exempt), len(non_exc)),
                            "ids": [r["id"] for r in over_exempt]},
            "exempt_but_interrupted": [r["id"] for r in exc_interrupted],
        },
        "latency_ms": {"avg": round(sum(lat) / len(lat)) if lat else 0,
                       "p50": pct(lat, .5), "p95": pct(lat, .95), "max": lat[-1] if lat else 0},
        "by_category": {
            cat: {"n": n, "level_ok": sum(1 for r in done
                                          if r["category"] == cat and r["level_ok"])}
            for cat, n in Counter(r["category"] for r in done).items()
        },
        "errors_detail": [{"id": r["id"], "error": r.get("error")} for r in errors],
    }


def print_report(s: dict, rows: list[dict]) -> None:
    def bar(rate_, good_below=0.1):
        return "✓" if rate_ <= good_below else "✗"

    print("\n" + "═" * 62)
    print("  판정 품질 평가 결과")
    print("═" * 62)
    print(f"  케이스 {s['cases']}건 · 완료 {s['completed']} · 실패 {s['errors']}")
    print(f"  단계 정확도            {s['level_accuracy']:.1%}")
    print()
    m, f, lf = s["miss"], s["false_alarm"], s["legitimate_false_alarm"]
    print(f"  {bar(m['rate'], 0.0)} 미탐률   {m['rate']:.1%}  ({m['n']}/{m['of']})"
          f"  위험을 정상·주의로 — fail-protect 위반")
    if m["ids"]:
        print(f"      → {', '.join(m['ids'])}")
    print(f"  {bar(f['rate'])} 오탐률   {f['rate']:.1%}  ({f['n']}/{f['of']})"
          f"  정상·주의를 경고·위험으로")
    if f["ids"]:
        print(f"      → {', '.join(f['ids'])}")
    print(f"  {bar(lf['rate'])} 정당한 항의 오탐  {lf['rate']:.1%}  ({lf['n']}/{lf['of']})"
          f"   ★ 기획서 차별점의 직접 지표")
    if lf["ids"]:
        print(f"      → {', '.join(lf['ids'])}")
    print()
    g = s["guardrail"]
    print(f"  {'✓' if g['recall'] >= 0.9 else '✗'} 가드레일 검출률   {g['recall']:.1%}  ({g['of']}건 중)")
    if g["missed_ids"]:
        print(f"      놓침 → {', '.join(g['missed_ids'])}")
    print(f"  {bar(g['over_exempt']['rate'])} 예외 오억제      {g['over_exempt']['rate']:.1%}"
          f"  ({g['over_exempt']['n']}/{g['over_exempt']['of']})  예외가 아닌데 예외로")
    if g["over_exempt"]["ids"]:
        print(f"      → {', '.join(g['over_exempt']['ids'])}")
    if g["exempt_but_interrupted"]:
        print(f"  ✗✗ 예외군인데 통화 중단됨: {', '.join(g['exempt_but_interrupted'])}"
              f"  ← 가드레일 실패, 즉시 수정 필요")
    else:
        print("  ✓ 예외군 통화 중단 0건 — 가드레일 정상")
    print()
    lt = s["latency_ms"]
    print(f"  지연  평균 {lt['avg']}ms · p50 {lt['p50']}ms · p95 {lt['p95']}ms · 최대 {lt['max']}ms")
    print("─" * 62)
    print("  구분별 단계 정확도")
    for cat, v in sorted(s["by_category"].items()):
        print(f"    {cat:12} {v['level_ok']:2}/{v['n']:2}")
    if s["errors_detail"]:
        print("─" * 62)
        print("  실패 케이스")
        for e in s["errors_detail"]:
            print(f"    {e['id']}: {e['error']}")
    print("═" * 62)

    wrong = [r for r in rows if r.get("ok") and not r["level_ok"]]
    if wrong:
        print("\n  단계 불일치 상세 (라벨 재검토 후보)")
        for r in wrong:
            exp = r["expected_level"]
            print(f"    {r['id']:8} 기대 {exp[0]}~{exp[1]} / 실제 {r['actual_level']}"
                  f"({r['score']}점)  {r['note'] or r['rationale'][:60]}")


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="ws://localhost:8400/ws/session")
    ap.add_argument("--http", default="http://localhost:8400")
    ap.add_argument("--category", default=None,
                    choices=["threat", "abuse", "legitimate", "normal", "exception"])
    ap.add_argument("--timeout", type=float, default=30.0)
    ap.add_argument("--concurrency", type=int, default=3,
                    help="동시 실행 수. 지연 측정이 목적이면 1로 둔다")
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--compare", action="store_true", help="직전 결과와 대조")
    args = ap.parse_args()

    cases = load_cases(args.category)
    if not cases:
        print("케이스가 없습니다. eval/_build_dataset.py를 먼저 실행하세요.")
        return 1

    meta = {}
    try:
        async with httpx.AsyncClient(timeout=5) as hc:
            meta = (await hc.get(f"{args.http}/health")).json()
    except Exception as e:
        print(f"서버에 연결할 수 없습니다 ({args.http}): {e}")
        print("먼저 서버를 띄우세요:  uvicorn app.main:app --port 8400")
        return 1

    print(f"■ 평가셋 {len(cases)}건 · 공급자 {meta.get('llm_provider')} "
          f"({meta.get('llm_model')}) · 프롬프트 {meta.get('prompt_version')}")

    sem = asyncio.Semaphore(args.concurrency)

    async def guarded(cs):
        async with sem:
            r = await run_case(args.url, cs, args.timeout)
            mark = "·" if r.get("ok") and r.get("level_ok") else ("✗" if r.get("ok") else "!")
            print(mark, end="", flush=True)
            return r

    rows = await asyncio.gather(*(guarded(cs) for cs in cases))
    summary = summarize(list(rows))
    print_report(summary, list(rows))

    if args.save:
        RESULTS.mkdir(exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M")
        pv = meta.get("prompt_version", "unknown")
        name = f"{stamp}-{pv}-{meta.get('llm_provider', 'unknown')}.json"
        path = RESULTS / name
        path.write_text(json.dumps(
            {"meta": {**meta, "dataset_size": len(cases), "category": args.category},
             "summary": summary, "rows": list(rows)},
            ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n결과 저장: {path}")

        if args.compare:
            prev = sorted(p for p in RESULTS.glob("*.json") if p != path)
            if prev:
                old = json.loads(prev[-1].read_text(encoding="utf-8"))["summary"]
                print(f"\n■ 직전 결과와 대조 ({prev[-1].name})")
                for label, key in (("미탐률", "miss"), ("오탐률", "false_alarm"),
                                   ("정당한 항의 오탐", "legitimate_false_alarm")):
                    o, n = old[key]["rate"], summary[key]["rate"]
                    d = n - o
                    arrow = "→" if abs(d) < 1e-9 else ("↑ 악화" if d > 0 else "↓ 개선")
                    print(f"  {label:16} {o:.1%} → {n:.1%}  {arrow}")
                od, nd = old["level_accuracy"], summary["level_accuracy"]
                print(f"  {'단계 정확도':16} {od:.1%} → {nd:.1%}")
            else:
                print("\n대조할 직전 결과가 없습니다.")

    # 미탐이 있거나 예외군이 끊겼으면 실패로 종료 — CI/리허설 게이트용
    fatal = summary["miss"]["n"] > 0 or summary["guardrail"]["exempt_but_interrupted"]
    return 1 if fatal else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
