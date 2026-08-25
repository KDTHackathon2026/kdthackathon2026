"""시나리오 재생 테스트 클라이언트.

시나리오 JSON의 메시지를 순서대로 서버에 보내고, evaluate 요청마다 assessment 응답을
받아 보기 좋게 출력한다. 러스트 클라이언트가 구현할 왕복 흐름의 레퍼런스이기도 하다.

전체 시나리오를 한 번에 돌리는 리허설 모드가 있다. 리허설 때마다 사람이 대본을 읽을
필요가 없고, 9/2 현장에서 클라이언트에 문제가 생겨도 서버 동작을 단독 시연할 수 있다.

사용법:
    python scripts/test_client.py scripts/scenario_악성통화.json
    python scripts/test_client.py --all                 # 시나리오 전체 순차 재생
    python scripts/test_client.py --all --realtime      # 발화 간격을 실제 속도로 재생 (시연용)
    python scripts/test_client.py scripts/scenario_예외응급.json --url ws://host:8400/ws/session
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

import websockets

LEVEL_MARK = {0: "🟢", 1: "🟡", 2: "🟠", 3: "🔴"}
GUARD_MARK = {"emergency": "🚑", "vulnerable": "🧓", "legitimate_complaint": "📋"}
DEFAULT_SCENARIOS = ["scenario_정상통화.json", "scenario_악성통화.json",
                     "scenario_예외응급.json", "scenario_정당한항의.json"]


def _print_partial(res: dict) -> None:
    risk = res["risk"]
    print(f"  ⚡ 선송신 (assessment_partial): "
          f"{LEVEL_MARK.get(risk['level'], '?')} {risk['score']}점 · {risk['level_name']}"
          f"  ← 스크립트 도착 전에 대시보드가 먼저 움직인다")


def _print_assessment(res: dict) -> None:
    risk = res["risk"]
    mark = LEVEL_MARK.get(risk["level"], "?")
    print(f"\n  ┌─ assessment (request_id={res['request_id']}, 발화 #{res['utterance_seq']})")
    print(f"  │ 위험도: {mark} {risk['score']}점 · {risk['level_name']}(lv{risk['level']})")
    print(f"  │ 권고 조치: {risk['recommended_action']}")
    interrupt = risk.get("call_interrupt", False)
    print(f"  │ 전화중단 플래그: {'⚡ 활성화' if interrupt else '비활성'}")
    g = res.get("guardrail") or {}
    if g.get("exempt"):
        gm = GUARD_MARK.get(g.get("category"), "🛡")
        print(f"  │ {gm} 예외 가드레일: {g.get('category')} — {g.get('reason')}")
        print(f"  │    우회 대상: {g.get('route_to') or '(없음, 통상 응대 유지)'}")
        if not interrupt and risk["score"] >= 90:
            print("  │    ↳ 점수는 중단 임계를 넘었지만 예외군이므로 통화를 끊지 않는다")
    spans = res.get("evidence_spans") or []
    if spans:
        quotes = " / ".join(f"#{s['seq']} \"{s['quote']}\"({s['tag']})" for s in spans)
        print(f"  │ 판단 근거 발화: {quotes}")
    sb = res.get("signal_breakdown") or {}
    if any(sb.values()):
        print(f"  │ 신호 비중: 언어 {sb.get('language')}% · 음향 {sb.get('acoustic')}%"
              f" · 맥락 {sb.get('context')}%  (모델 자기보고)")
    print(f"  │ 판단 근거: {res['rationale']}")
    print(f"  │ 대응 방침: {res['response_script']['approach']}")
    for line in res["response_script"]["lines"]:
        print(f"  │   · \"{line}\"")
    refs = ", ".join(f"{r['collection']}/{r['doc_id']}" for r in res.get("references", []))
    print(f"  │ RAG 근거: {refs or '(없음)'}")
    llm = res["llm"]
    verify = f" · 자기검증 {llm['verification']}" if llm.get("verification") else ""
    print(f"  └─ llm: {llm['provider']}({llm['model']}) {llm['latency_ms']}ms"
          f" · prompt {llm.get('prompt_version', '?')}{verify}")


async def run(scenario_path: str, url: str, realtime: bool = False) -> int:
    data = json.loads(Path(scenario_path).read_text(encoding="utf-8"))
    print(f"■ 시나리오: {data['name']}")
    print(f"  {data.get('description', '')}")
    print(f"  서버: {url}\n")

    failures = 0
    prev_end_ms = 0
    async with websockets.connect(url) as ws:
        for msg in data["messages"]:
            mtype = msg["type"]
            if mtype == "session_start":
                await ws.send(json.dumps(msg))
                ack = json.loads(await ws.recv())
                ok = ack.get("type") == "session_ack"
                feats = ", ".join(ack.get("enabled_features") or []) or "(없음)"
                print(f"▶ session_start → {'session_ack ✓' if ok else f'예상외 응답: {ack}'}"
                      f"  선택 기능: {feats}")
                failures += 0 if ok else 1
            elif mtype == "utterance":
                if realtime:
                    # 실제 발화 간격만큼 쉬어 시연 속도를 재현한다 (최대 4초로 제한)
                    gap = max(0, msg.get("started_at_ms", prev_end_ms) - prev_end_ms) / 1000
                    await asyncio.sleep(min(gap, 4.0))
                    prev_end_ms = msg.get("ended_at_ms", prev_end_ms)
                await ws.send(json.dumps(msg))
                who = "고객" if msg["speaker"] == "customer" else "상담사"
                lr = msg.get("local_risk", {})
                print(f"▶ 발화 #{msg['seq']} {who}: {msg['text']}"
                      f"  (로컬 {lr.get('score', 0):.0f}점)")
            elif mtype == "evaluate":
                await ws.send(json.dumps(msg))
                print(f"▶ evaluate ({msg['reason']}) 전송 → 응답 대기...")
                while True:
                    try:
                        res = json.loads(await asyncio.wait_for(ws.recv(), timeout=30))
                    except asyncio.TimeoutError:
                        print("  ✗ 30초 내 응답 없음"); failures += 1; break
                    kind = res.get("type")
                    if kind == "assessment_partial":
                        _print_partial(res)
                        continue          # 최종 assessment를 계속 기다린다
                    if kind == "assessment":
                        _print_assessment(res)
                    elif kind == "error" and res.get("code") == "superseded":
                        print(f"  ↷ superseded ({res.get('request_id')}) — 상위 트리거로 대체됨")
                    else:
                        print(f"  ✗ 예상외 응답: {res}"); failures += 1
                    break
                print()
            elif mtype == "session_end":
                await ws.send(json.dumps(msg))
                print("▶ session_end 전송 — 시나리오 종료")

    print(f"\n결과: {'전 구간 정상 ✓' if failures == 0 else f'실패 {failures}건 ✗'}")
    return failures


async def run_all(url: str, realtime: bool) -> int:
    """시나리오 전체 순차 재생 — 리허설 1회를 명령 한 줄로."""
    base = Path(__file__).parent
    total = 0
    results: list[tuple[str, int]] = []
    for name in DEFAULT_SCENARIOS:
        path = base / name
        if not path.exists():
            print(f"⚠ 시나리오 없음: {path}")
            continue
        print("\n" + "═" * 66)
        f = await run(str(path), url, realtime)
        results.append((name, f))
        total += f
    print("\n" + "═" * 66)
    print("  리허설 요약")
    for name, f in results:
        print(f"    {'✓' if f == 0 else '✗'} {name}  {'정상' if f == 0 else f'실패 {f}건'}")
    print("═" * 66)
    return total


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("scenario", nargs="?", help="시나리오 JSON 경로")
    ap.add_argument("--all", action="store_true", help="시나리오 전체 순차 재생")
    ap.add_argument("--realtime", action="store_true",
                    help="발화 간격을 실제 속도로 재생 (시연용)")
    ap.add_argument("--url", default="ws://localhost:8400/ws/session")
    args = ap.parse_args()
    if args.all:
        sys.exit(1 if asyncio.run(run_all(args.url, args.realtime)) else 0)
    if not args.scenario:
        ap.error("시나리오 경로를 주거나 --all을 사용하세요")
    sys.exit(1 if asyncio.run(run(args.scenario, args.url, args.realtime)) else 0)
