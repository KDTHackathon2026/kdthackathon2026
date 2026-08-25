# 보이스가드 LLM 서버

클라이언트(상담사 PC)의 로컬 판단을 발화 구간 단위로 보완하는 심층 위험도 평가 서버.
FastAPI + WebSocket + ChromaDB(RAG). 설계 근거와 메시지 계약은
[`docs/llm-server-설계문서.md`](docs/llm-server-설계문서.md) 참고.

**v2(본선 강화)에서 늘어난 것** — 상세는
[`docs/v2-프로토콜-변경사항.md`](docs/v2-프로토콜-변경사항.md).
v1 클라이언트는 코드 수정 없이 그대로 동작한다.

| | |
| --- | --- |
| 예외 가드레일 | 응급·취약계층·정당한 항의를 판정해 통화 중단만 억제 (`assessment.guardrail`) |
| 판단 근거 시각화 | 어느 발화가 판단에 기여했는지 (`evidence_spans`·`signal_breakdown`) |
| 점수 선송신 | 스크립트를 기다리지 않고 대시보드를 먼저 갱신 (`assessment_partial`, 옵트인) |
| 관리자 실시간 채널 | 위험 통화를 관리자 화면에 자동 push (`/ws/admin`) |
| 증거 패키지 | 타임라인·근거·법령·무결성 해시 (`GET /evidence/{id}[.html]`) |
| 장애 격리 | 타임아웃·재시도·서킷 브레이커 + mock 자동 강등 |
| 고위험 자기검증 | 75점 이상일 때만 2차 확인으로 오탐 억제 |
| 평가 중복 억제 | 세션당 평가 1건, 우선순위로 정리 (`error(superseded)`) |
| 판정 품질 평가셋 | 오탐·미탐을 숫자로 (`eval/`) |
| 관측성 | p50/p95 지연·단계 분포 (`GET /metrics`) |

## 빠른 시작 (API 키 불필요)

```bash
cd llm-server
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # 기본 LLM_PROVIDER=mock
uvicorn app.main:app --reload --port 8400
```

- 기동 시 `knowledge/` 지식문서 **3종**(판단 기준·대응 매뉴얼·예외 가드레일)이 자동 인제스트된다.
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

### 시나리오 재생 / 리허설 (서버 기동 상태에서)

```bash
python scripts/test_client.py --all              # 시나리오 4종 순차 재생 = 리허설 1회
python scripts/test_client.py --all --realtime   # 발화 간격을 실제 속도로 (시연용)
python scripts/test_client.py scripts/scenario_예외응급.json
```

| 시나리오 | 확인 사항 |
| --- | --- |
| `scenario_정상통화.json` | 평상 응대 — 단계가 올라가지 않는다 |
| `scenario_악성통화.json` | periodic → score_threshold → hard_keyword 격상, 마지막에 `call_interrupt=true` |
| `scenario_예외응급.json` | **100점 위험이지만 `call_interrupt=false`** — 예외 가드레일의 시연 장면 |
| `scenario_정당한항의.json` | 거친 표현이지만 경고 이상으로 올라가지 않는다 (오탐 방어) |

`test_client.py`는 러스트 클라이언트가 구현할 왕복 흐름의 레퍼런스도 겸한다.
클라이언트에 문제가 생겨도 이 도구로 서버 동작을 단독 시연할 수 있다.
메시지 형식은 `docs/메시지정의서.md`와 `docs/v2-프로토콜-변경사항.md` 참고.

### 판정 품질 평가 (오탐·미탐 측정)

```bash
python eval/run.py                  # 전체 70건
python eval/run.py --save --compare # 결과 저장 + 직전 결과와 대조
```

미탐률·오탐률·정당한 항의 오탐률·가드레일 검출률·p50/p95 지연을 산출한다.
자세한 내용과 라벨링 원칙은 [`eval/README.md`](eval/README.md).

> **발표에 쓸 숫자는 반드시 실제 공급자로 측정할 것.** mock은 키워드 매칭이라
> 판단 품질을 대표하지 못한다.

## 지식문서(RAG) 교체

| 파일 | 컬렉션 | 역할 |
| --- | --- | --- |
| `knowledge/risk_criteria.md` | `risk_criteria` | 위험도 판단 기준 |
| `knowledge/response_guidelines.md` | `response_guidelines` | 단계별 대응 매뉴얼 |
| `knowledge/exception_rules.md` | `exception_rules` | 예외 가드레일 판정 기준 |

셋 다 초안이다. 실제 자료로 교체 후 서버 재기동 또는 `POST /rag/reindex` 호출.
섹션 제목에 단계명(정상/주의/경고/위험)을 넣으면 단계 태그가 자동으로 붙는다.

교체 후보 (공개 자료):
[산업안전보건법 제41조](https://www.law.go.kr/LSW//lsLawLinkInfo.do?lsJoLnkSeq=1000996836&lsId=001766&chrClsCd=010202&print=print) ·
[국민권익위 특별민원 대응 매뉴얼](https://www.data.go.kr/data/15048652/fileData.do) ·
[행안부 악성민원 대응 공무원 보호 현장 조치](https://mois.go.kr/cmm/fms/FileDown.do?atchFileId=FILE_00134659vRkm6fL&fileSn=1)

지식문서를 바꾸면 `eval/run.py`로 전후를 비교해 개선 폭을 확인할 것.

## 운영 파라미터

| 환경변수 | 기본값 | 효과 |
| --- | --- | --- |
| `LLM_TIMEOUT_SEC` | 8.0 | LLM 호출 타임아웃 (클라이언트 권장 대기 10초보다 안쪽) |
| `LLM_RETRIES` | 1 | 타임아웃·오류 시 재시도 횟수 |
| `LLM_FAILURE_THRESHOLD` | 3 | 연속 실패 이 횟수부터 mock으로 강등 |
| `LLM_RECOVERY_SEC` | 60 | 강등 유지 시간. 이후 1회 재시도로 자동 복구 |
| `VERIFY_THRESHOLD` | 75 | 이 점수 이상일 때만 자기검증 2차 호출. 0이면 비활성 |
| `PARTIAL_ASSESSMENT` | true | `assessment_partial` 지원 여부 (클라이언트가 요청해야 실제 송신) |
| `SINGLE_FLIGHT_EVALUATION` | true | 세션당 평가 1건 제한 |
| `CALL_INTERRUPT_THRESHOLD` | 90 | 전화중단 자동 개시 문턱 |
| `RAG_TOP_K` | 2 | 컬렉션당 검색 청크 수 — 근거 풍부함 ↔ 지연 |
| `CONTEXT_WINDOW_UTTERANCES` | 30 | 평가에 싣는 최근 발화 수 |

## 클라이언트와 공유하는 값

`app/risk.py`의 위험 단계 경계(25/50/75)·권고 조치·히스테리시스(5)는 웹 프로토타입
`voiceguard/index.html`의 `LEVELS`/`HYSTERESIS`와 동기화되어 있다. 한쪽을 바꾸면 다른 쪽도 맞출 것.
