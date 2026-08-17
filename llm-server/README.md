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

`.env`에서 공급자 하나를 고르면 된다. 코드 수정은 불필요하다.

```bash
# Anthropic Claude
LLM_PROVIDER=anthropic
ANTHROPIC_API_KEY=sk-ant-...
LLM_MODEL=claude-haiku-4-5     # 빠름 / claude-sonnet-5 등 정밀 모델도 가능

# OpenAI
LLM_PROVIDER=openai
OPENAI_API_KEY=sk-...
LLM_MODEL=gpt-5.6-luna         # gpt-5.6-terra / gpt-5.6-sol

# xAI Grok
LLM_PROVIDER=grok
XAI_API_KEY=xai-...
LLM_MODEL=grok-4.6             # grok-4.5 / grok-4.3 …
```

| 공급자 | 추가 설치 | 비고 |
| --- | --- | --- |
| `mock` | — | 기본값. API 키 없이 전체 파이프라인 동작 |
| `anthropic` | `pip install anthropic` | requirements.txt에 포함됨 |
| `openai` | 없음 | httpx로 직접 호출 |
| `grok` | 없음 | httpx로 직접 호출 (xAI는 OpenAI 호환 API) |

### 공급자 비교 (악성통화 시나리오, 동일 프롬프트·RAG)

| 공급자 / 모델 | 점수 추이 | 서버 지연 | 단가($/MTok) |
| --- | --- | --- | --- |
| `openai` / `gpt-5.6-luna` | 58 → 68 → **96** ⚡ | **2.9 / 3.5 / 3.8초** | 0.20 / 1.20 |
| `anthropic` / `claude-haiku-4-5` | 62 → 68 → 85 | 3.5 / 3.6 / 5.0초 | 1 / 5 |
| `grok` / `grok-4.6` | 58 → 68 → 86 | 3.5 / **11.7 / 12.6초** | — |

세 공급자 모두 단계적 격상을 정확히 잡았고 실패 0건. 마지막 협박 발화에서
`gpt-5.6-luna`만 전화중단 임계값(`CALL_INTERRUPT_THRESHOLD=90`)을 넘겼다 —
플래그 발동 여부는 모델의 점수 보정에 좌우되므로 임계값은 쓰는 모델에 맞춰 조정한다.

**추론 설정이 지연을 좌우한다.** GPT-5.x와 Grok 4.x는 추론 모델이라 기본값이 켜져 있다.
이 서버는 `OPENAI_REASONING_EFFORT=none`(끔), `XAI_REASONING_EFFORT=low`를 기본으로 둔다.
Grok은 추론을 끌 수 없어 `low`가 하한이고, 그래서 지연 편차가 크다.
추론을 켜둘 경우 **추론 토큰이 `LLM_MAX_TOKENS`를 잠식해 본문이 빈 채로 돌아올 수 있다.**

공통 옵션: `LLM_MAX_TOKENS`(기본 400, 출력 상한 — 지연에 직결).

### Grok 사용 시 주의

Grok 4.x는 **추론을 끌 수 없다.** 기본 `reasoning_effort=high`로는 실측 29초가 걸려
실시간 통화에 쓸 수 없으므로, 이 서버는 `XAI_REASONING_EFFORT`를 **`low`로 기본 설정**한다
(`low|medium|high|xhigh`, 빈 값이면 파라미터를 보내지 않음 — 비추론 모델용).

`low`로도 실측 지연이 **3.0 / 8.9 / 15.1초**로 편차가 크다. 같은 시나리오에서
`claude-haiku-4-5`는 2.9~4.4초였으므로, 지연이 중요한 데모에는 Claude 쪽이 안정적이다.
Grok으로 데모하려면 `voiceguard/index.html`의 `EVAL_TIMEOUT_MS`(기본 15초)를
25~30초로 올려야 응답이 폐기되지 않는다.

엔드포인트를 바꿔야 하면 `XAI_BASE_URL`(기본 `https://api.x.ai/v1`).

## 테스트

```bash
pytest tests/ -v
```

mock 공급자로 WebSocket 왕복(세션 시작 → 발화 누적 → 평가 요청 → assessment 수신)을 검증한다.

### 시나리오 기능 테스트 (서버 기동 상태에서)

```bash
python scripts/test_client.py scripts/scenario_정상통화.json
python scripts/test_client.py scripts/scenario_악성통화.json
```

시나리오 JSON의 메시지(발화·트리거)를 순서대로 재생하고 assessment 응답을 출력한다.
악성 시나리오는 트리거 3종(periodic → score_threshold → hard_keyword)이 순서대로 발생하며,
마지막 평가에서 전화중단 플래그(`call_interrupt=true`)까지 확인된다. `test_client.py`는
러스트 클라이언트가 구현할 왕복 흐름의 레퍼런스도 겸한다. 메시지 형식은
`docs/메시지정의서.md` 참고.

## 지식문서(RAG) 교체

`knowledge/risk_criteria.md`(위험도 판단 기준), `knowledge/response_guidelines.md`(단계별 대응
매뉴얼)는 초안이다. 실제 자료로 교체 후 서버 재기동 또는 `POST /rag/reindex` 호출.

## 클라이언트와 공유하는 값

`app/risk.py`의 위험 단계 경계(25/50/75)·권고 조치·히스테리시스(5)는 웹 프로토타입
`voiceguard/index.html`의 `LEVELS`/`HYSTERESIS`와 동기화되어 있다. 한쪽을 바꾸면 다른 쪽도 맞출 것.
