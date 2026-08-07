"""시나리오 재생 테스트 클라이언트.

시나리오 JSON의 메시지를 순서대로 서버에 보내고, evaluate 요청마다 assessment 응답을
받아 보기 좋게 출력한다. 러스트 클라이언트가 구현할 왕복 흐름의 레퍼런스이기도 하다.

사용법:
    python scripts/test_client.py scripts/scenario_악성통화.json
    python scripts/test_client.py scripts/scenario_정상통화.json --url ws://localhost:8400/ws/session
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

import websockets

LEVEL_MARK = {0: "🟢", 1: "🟡", 2: "🟠", 3: "🔴"}


def _print_assessment(res: dict) -> None:
    risk = res["risk"]
    mark = LEVEL_MARK.get(risk["level"], "?")
    print(f"\n  ┌─ assessment (request_id={res['request_id']}, 발화 #{res['utterance_seq']})")
    print(f"  │ 위험도: {mark} {risk['score']}점 · {risk['level_name']}(lv{risk['level']})")
    print(f"  │ 권고 조치: {risk['recommended_action']}")
    interrupt = risk.get("call_interrupt", False)
    print(f"  │ 전화중단 플래그: {'⚡ 활성화' if interrupt else '비활성'}")
    print(f"  │ 판단 근거: {res['rationale']}")
    print(f"  │ 대응 방침: {res['response_script']['approach']}")
    for line in res["response_script"]["lines"]:
        print(f"  │   · \"{line}\"")
    refs = ", ".join(f"{r['collection']}/{r['doc_id']}" for r in res.get("references", []))
    print(f"  │ RAG 근거: {refs or '(없음)'}")
    llm = res["llm"]
    print(f"  └─ llm: {llm['provider']}({llm['model']}) {llm['latency_ms']}ms")


async def run(scenario_path: str, url: str) -> int:
    data = json.loads(Path(scenario_path).read_text(encoding="utf-8"))
    print(f"■ 시나리오: {data['name']}")
    print(f"  {data.get('description', '')}")
    print(f"  서버: {url}\n")

    failures = 0
    async with websockets.connect(url) as ws:
        for msg in data["messages"]:
            mtype = msg["type"]
            if mtype == "session_start":
                await ws.send(json.dumps(msg))
                ack = json.loads(await ws.recv())
                ok = ack.get("type") == "session_ack"
                print(f"▶ session_start → {'session_ack ✓' if ok else f'예상외 응답: {ack}'}")
                failures += 0 if ok else 1
            elif mtype == "utterance":
                await ws.send(json.dumps(msg))
                who = "고객" if msg["speaker"] == "customer" else "상담사"
                lr = msg.get("local_risk", {})
                print(f"▶ 발화 #{msg['seq']} {who}: {msg['text']}"
                      f"  (로컬 {lr.get('score', 0):.0f}점)")
            elif mtype == "evaluate":
                await ws.send(json.dumps(msg))
                print(f"▶ evaluate ({msg['reason']}) 전송 → 응답 대기...")
                try:
                    res = json.loads(await asyncio.wait_for(ws.recv(), timeout=30))
                except asyncio.TimeoutError:
                    print("  ✗ 30초 내 응답 없음"); failures += 1; continue
                if res.get("type") == "assessment":
                    _print_assessment(res)
                else:
                    print(f"  ✗ 예상외 응답: {res}"); failures += 1
                print()
            elif mtype == "session_end":
                await ws.send(json.dumps(msg))
                print("▶ session_end 전송 — 시나리오 종료")

    print(f"\n결과: {'전 구간 정상 ✓' if failures == 0 else f'실패 {failures}건 ✗'}")
    return failures


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("scenario", help="시나리오 JSON 경로")
    ap.add_argument("--url", default="ws://localhost:8400/ws/session")
    args = ap.parse_args()
    sys.exit(1 if asyncio.run(run(args.scenario, args.url)) else 0)
