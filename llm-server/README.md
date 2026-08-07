# 보이스가드 LLM 서버

클라이언트(상담사 PC)의 로컬 판단을 발화 구간 단위로 보완하는 심층 위험도 평가 서버.
FastAPI + WebSocket + ChromaDB(RAG). 설계 근거와 메시지 계약은
[`docs/llm-server-설계문서.md`](docs/llm-server-설계문서.md) 참고.

## 빠른 시작 (API 키 불필요)

```bash
cd llm-server
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # 기본 LLM_PROVIDER=mock
uvicorn app.main:app --reload --port 8400
```

- 기동 시 `knowledge/` 지식문서 2종이 자동으로 ChromaDB에 인제스트된다.
- `GET http://localhost:8400/health` 로 상태 확인.
- WebSocket: `ws://localhost:8400/ws/session` — 메시지 계약은 설계문서 4절.

기본 `mock` 공급자는 규칙 기반이라 **API 키 없이 전체 파이프라인이 동작**한다.
클라이언트(러스트 서버 연동 레이어) 개발을 LLM 계약 전에 바로 시작할 수 있다.

## 도커로 실행

```bash
cd llm-server
docker compose up --build -d
curl http://localhost:8400/health
```

- `.env`가 있으면 자동 주입되고, 없어도 `mock` 공급자로 기동한다.
- ChromaDB 인덱스는 `chroma-data` 볼륨에 영속화된다.
- `knowledge/`는 읽기 전용 마운트라 호스트에서 문서 교체 후 `POST /rag/reindex`만 호출하면 된다.

## 실제 LLM 연결 (모델 확정 시)

`.env`에서:

```bash
LLM_PROVIDER=anthropic        # 또는 openai
ANTHROPIC_API_KEY=sk-...
LLM_MODEL=<확정된 모델명>
```

그리고 `pip install anthropic` (또는 `openai`). 코드 수정 불필요.

## 테스트

```bash
pytest tests/ -v
```

mock 공급자로 WebSocket 왕복(세션 시작 → 발화 누적 → 평가 요청 → assessment 수신)을 검증한다.

## 지식문서(RAG) 교체

`knowledge/risk_criteria.md`(위험도 판단 기준), `knowledge/response_guidelines.md`(단계별 대응
매뉴얼)는 초안이다. 실제 자료로 교체 후 서버 재기동 또는 `POST /rag/reindex` 호출.

## 클라이언트와 공유하는 값

`app/risk.py`의 위험 단계 경계(25/50/75)·권고 조치·히스테리시스(5)는 웹 프로토타입
`voiceguard/index.html`의 `LEVELS`/`HYSTERESIS`와 동기화되어 있다. 한쪽을 바꾸면 다른 쪽도 맞출 것.
