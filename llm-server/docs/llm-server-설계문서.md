# 보이스가드 LLM 서버 — 구현 설계문서

> 상태: v1 (2026-08-06) — 코드 스캐폴드와 함께 배포
> 근거 문서: `전체기술설명문서.md` 5절(LLM 서버)·6.1절(서버 연동 레이어),
> 웹 프로토타입 `voiceguard/index.html`(위험도 엔진·LLM 평가 트리거 정책)

---

## 1. 역할과 경계

LLM 서버는 클라이언트(상담사 PC)의 **로컬 판단을 발화 구간 단위로 보완하는 심층 판단 경로**다.

- 클라이언트의 위험 감지·보호 재생은 서버 왕복 없이 로컬에서 완결된다. **서버 응답이 늦거나
  실패해도 클라이언트 보호 동작에는 영향이 없어야 한다** (fail-protect 원칙과 정합).
- 서버는 발화 구간 데이터(전사 + 유해 발언 판정 + 감정·운율 판단 결과)를 수신·누적하고,
  평가 트리거 시점에 RAG 기반으로 최종 위험도와 대응 스크립트를 생성해 돌려준다.

## 2. 기존 구현(웹 프로토타입)에서 이어받는 설계

`voiceguard/index.html`에서 이미 검증된 체계를 서버 계약에 그대로 반영한다.

| 항목 | 프로토타입 값 | 서버 반영 |
| --- | --- | --- |
| 위험도 점수 | 0~100 | 동일 (`risk.score`) |
| 위험 단계 | 정상(0)/주의(25)/경고(50)/위험(75) | 동일 4단계, 경계값 공유 (`app/risk.py`) |
| 단계별 권고 조치 | 평상 응대 유지 / 진정 유도 화법 제시 / 녹취 고지+관리자 알림 / 통화 이관 권고 | 동일 문자열을 서버 응답에 포함 |
| 히스테리시스 | 하향 전환 여유폭 5점 | 서버도 하향 판정 시 동일 규칙 적용 |
| LLM 평가 트리거 | ① 하드 키워드(협박·성희롱) 즉시 ② 발화 점수 임계치(15) 초과 ③ 6발화마다 정기(누적 맥락) | **트리거 판단은 클라이언트 소유.** 서버는 클라이언트가 보낸 `evaluate` 요청의 `reason`(`hard_keyword` / `score_threshold` / `periodic` / `manual`)을 받아 처리만 한다 |

트리거 판단을 클라이언트에 두는 이유: 로컬 우선 처리 원칙(2절)과 일치하고, 서버 장애 시에도
트리거·보호 로직이 살아 있으며, 프로토타입 구현을 그대로 러스트 코어로 이식할 수 있다.

## 3. 기술 스택

| 구성 | 선택 | 비고 |
| --- | --- | --- |
| 웹 프레임워크 | Python 3.11+, FastAPI | 문서 확정 사항 |
| 전송 | WebSocket (`/ws/session`) | 클라이언트 서버 연동 레이어(Rust·WebSocket)와 대응 |
| 벡터DB | ChromaDB (PersistentClient, 임베디드 모드) | 별도 서버 불필요 — 해커톤 데모에 최적 |
| 임베딩 | Chroma 기본(all-MiniLM-L6-v2) → 한국어 성능 필요 시 `jhgan/ko-sroberta-multitask` 등으로 교체 가능하도록 설정값化 | `EMBEDDING_MODEL` 환경변수 |
| LLM | **미정 유지.** `LLMProvider` 추상 인터페이스 + 공급자 어댑터(anthropic/openai/mock) | `LLM_PROVIDER` 환경변수로 선택, 기본 `mock` |

`mock` 공급자는 API 키 없이 규칙 기반으로 그럴듯한 평가를 돌려주므로, 클라이언트 연동
개발·데모 리허설을 LLM 계약 체결 전에 시작할 수 있다.

## 4. WebSocket 메시지 계약

모든 메시지는 JSON이며 `type` 필드로 구분한다. 클라이언트 → 서버 4종, 서버 → 클라이언트 3종.

### 4.1 클라이언트 → 서버

```jsonc
// 통화 세션 시작
{ "type": "session_start", "session_id": "uuid", "agent_id": "counselor-01",
  "started_at": "2026-08-06T10:00:00+09:00", "meta": {} }

// 발화 구간 1건 (트리거 여부와 무관하게 매 발화 전송 — 서버가 맥락 누적)
{ "type": "utterance",
  "seq": 12,                       // 세션 내 단조 증가
  "speaker": "customer",           // customer | agent
  "text": "전사 텍스트",
  "started_at_ms": 34200, "ended_at_ms": 37900,   // 세션 시작 기준 상대시각
  "toxicity": {                    // 로컬 유해 발언 판정 결과
    "is_toxic": true, "score": 0.91,
    "hard_categories": ["threat"]  // threat | harass … 하드 키워드 카테고리, 없으면 []
  },
  "emotion": {                     // 로컬 감정·운율 판단 결과 (필드 전부 선택적)
    "rms_spike": true, "pitch_trend": "rising",
    "speech_rate_sps": 7.1, "interruption": false, "arousal": 0.8
  },
  "local_risk": { "score": 62, "level": 2 }   // 클라이언트 위험도 엔진의 현재 누적값
}

// 심층 평가 요청 (클라이언트 트리거 정책이 발화와 별도로 전송)
{ "type": "evaluate", "request_id": "uuid", "utterance_seq": 12,
  "reason": "hard_keyword" }       // hard_keyword | score_threshold | periodic | manual

// 통화 세션 종료
{ "type": "session_end", "ended_at": "2026-08-06T10:12:00+09:00" }
```

### 4.2 서버 → 클라이언트

```jsonc
// 수신 확인 (utterance는 ack 생략 가능 — 기본은 무응답, 오류 시에만 error)
{ "type": "session_ack", "session_id": "uuid" }

// 심층 평가 결과
{ "type": "assessment", "request_id": "uuid", "utterance_seq": 12,
  "risk": { "score": 78, "level": 3, "level_name": "위험",
            "recommended_action": "통화 이관 권고" },
  "rationale": "판단 근거 요약 (LLM 생성)",
  "response_script": {
    "approach": "대응 방침 한 줄",
    "lines": ["상담사가 바로 읽을 수 있는 스크립트 문장", "..."]
  },
  "references": [                  // RAG 근거 (환각 억제·데모 신뢰성)
    { "collection": "risk_criteria", "doc_id": "rc-03", "snippet": "..." }
  ],
  "llm": { "provider": "mock", "model": "rule-based", "latency_ms": 12 } }

// 오류 (평가 실패가 클라이언트 보호 동작을 막지 않도록 항상 회복 가능해야 함)
{ "type": "error", "request_id": "uuid|null", "code": "llm_failure", "message": "..." }
```

### 4.3 REST 보조 엔드포인트

| 경로 | 용도 |
| --- | --- |
| `GET /health` | 헬스체크 (공급자·벡터DB 준비 상태 포함) |
| `POST /rag/reindex` | `knowledge/` 문서 재인제스트 (운영·데모 준비용) |

## 5. RAG 구조

문서 확정 사항대로 참고 자료 2종을 **별도 컬렉션**으로 관리한다.

| 컬렉션 | 원본 | 용도 |
| --- | --- | --- |
| `risk_criteria` | `knowledge/risk_criteria.md` | 위험도 판단 기준 가이드 — LLM이 위험도를 스스로 판단할 때 근거로 검색 |
| `response_guidelines` | `knowledge/response_guidelines.md` | 위험도 단계별 상담 대응 가이드라인 매뉴얼 — 판단된 단계에 맞는 스크립트 생성 근거 |

인제스트는 마크다운 섹션(`##`/`###`) 단위 청크로 분할하고, 청크 메타데이터에 위험 단계
태그(`level`)를 붙여 단계별 검색을 지원한다. 평가 흐름은 2단 검색이다:

1. 누적 대화 맥락으로 `risk_criteria` 검색 → LLM이 위험도 판단
2. 판단된 단계로 `response_guidelines`를 필터 검색 → 대응 방침·스크립트 생성

동봉된 knowledge 문서 2종은 **팀 검토용 초안**이다. 실제 사내 매뉴얼·정책 문서가 확보되면
같은 형식으로 교체하고 `POST /rag/reindex`만 호출하면 된다.

## 6. 디렉터리 구조

```
llm-server/
├── README.md                  # 설치·실행·테스트 방법
├── requirements.txt
├── .env.example               # LLM_PROVIDER, API 키, 모델명 등
├── docs/
│   └── llm-server-설계문서.md   # 이 문서
├── knowledge/
│   ├── risk_criteria.md       # RAG 자료 ① (초안)
│   └── response_guidelines.md # RAG 자료 ② (초안)
├── app/
│   ├── main.py                # FastAPI 앱, lifespan에서 RAG·공급자 초기화
│   ├── config.py              # pydantic-settings 기반 설정
│   ├── schemas.py             # 4.1~4.2 메시지 계약의 Pydantic 모델
│   ├── risk.py                # 위험 단계 경계·권고 조치·히스테리시스 (프로토타입과 값 공유)
│   ├── session.py             # 세션별 발화 누적·맥락 창 관리
│   ├── ws.py                  # /ws/session 엔드포인트 + 메시지 라우팅
│   ├── prompts.py             # 시스템 프롬프트·평가 프롬프트 템플릿
│   ├── assessor.py            # 평가 오케스트레이션 (RAG 2단 검색 → LLM → 응답 조립)
│   ├── llm/
│   │   ├── base.py            # LLMProvider 프로토콜 (complete_json)
│   │   ├── mock.py            # 규칙 기반 mock (API 키 불필요, 기본값)
│   │   ├── anthropic_provider.py  # Claude 어댑터 (선택 설치)
│   │   ├── openai_provider.py     # OpenAI 어댑터 (선택 설치)
│   │   └── factory.py         # LLM_PROVIDER 환경변수로 선택
│   └── rag/
│       ├── store.py           # Chroma PersistentClient 래퍼
│       ├── ingest.py          # knowledge/*.md → 섹션 청크 인제스트
│       └── retriever.py       # 2단 검색 (기준 가이드 / 단계별 매뉴얼)
└── tests/
    └── test_ws_flow.py        # mock 공급자로 WebSocket 왕복 통합 테스트
```

## 7. 미결정·후속 항목

- **LLM 모델 확정** — 어댑터 인터페이스만 고정. 확정 시 해당 provider 파일에 모델명·프롬프트
  튜닝만 반영하면 됨 (문서 8절 로드맵 5번 항목과 정합).
- **임베딩 모델 한국어 검증** — 기본 임베딩의 한국어 검색 품질이 부족하면 `EMBEDDING_MODEL`
  교체 후 재인제스트.
- **인증·암호화** — 데모 단계는 미적용. 상용화 시 WSS + 토큰 인증 필요.
- **관리자 알림 경로** — `assessment.risk.level >= 2`(경고) 시 관리자 대시보드로의 전파는
  이 서버 범위 밖(클라이언트 또는 별도 알림 채널)으로 두되, 필요 시 서버에서 webhook을
  쏘는 확장 지점을 `assessor.py`에 표시해 둠.
- **지식문서 실자료 교체** — knowledge 초안 2종을 팀이 검토·보강.
