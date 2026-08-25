"""서버 설정 — 환경변수(.env) 기반."""
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # LLM
    llm_provider: str = "mock"          # mock | anthropic | openai | grok
    llm_model: str = ""                 # 공급자 확정 시 기입 (미정 유지)
    llm_max_tokens: int = 400           # 응답 생성 상한 — 지연시간에 직결 (짧을수록 빠름)
    anthropic_api_key: str = ""
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    # GPT-5.x는 추론 모델이라 기본 추론이 켜져 있고, 추론 토큰이 출력 한도를 잠식한다.
    # 실시간 판정에는 불필요하므로 none. none|minimal|low|medium|high|xhigh|max,
    # 빈 값이면 파라미터를 보내지 않음(비추론 모델용)
    openai_reasoning_effort: str = "none"
    xai_api_key: str = ""                       # Grok (xAI)
    xai_base_url: str = "https://api.x.ai/v1"
    # Grok 4.x는 추론을 끌 수 없다. 기본 high는 실측 29초로 실시간에 부적합해 low로 둔다.
    # low | medium | high | xhigh, 빈 값이면 파라미터를 보내지 않음(비추론 모델용)
    xai_reasoning_effort: str = "low"

    # RAG
    chroma_dir: str = "./.chroma"
    knowledge_dir: str = "./knowledge"
    embedding_model: str = ""           # 빈 값이면 Chroma 기본 임베딩
    rag_top_k: int = 2                  # 컬렉션당 검색 청크 수 — 프롬프트 길이(=지연·비용)에 영향

    # 세션
    context_window_utterances: int = 30   # LLM 프롬프트에 싣는 최근 발화 수
    session_max_utterances: int = 500     # 한 통화에서 메모리에 보관할 최대 발화 수
    session_ttl_min: int = 30             # 활동 없이 이 시간이 지나면 메모리 해제 (DB 기록은 유지)

    # 통화 기록 영속화 (SQLite). 빈 값으로 두면 저장을 끄고 메모리만 사용한다.
    db_path: str = "./.data/voiceguard.db"

    # 위험도가 이 값 이상이면 assessment에 전화중단 플래그(call_interrupt) 활성화
    call_interrupt_threshold: int = 90

    # 장애 격리 — LLM 호출 타임아웃·재시도·서킷 브레이커
    # 타임아웃은 클라이언트 권장 대기(10초)보다 안쪽에 둔다.
    llm_timeout_sec: float = 8.0
    llm_retries: int = 1                  # 타임아웃·오류 시 재시도 횟수
    llm_failure_threshold: int = 3        # 연속 실패 이 횟수부터 mock으로 강등
    llm_recovery_sec: float = 60.0        # 강등 유지 시간(초). 이후 1회 재시도로 자동 복구

    # 고위험 판정 자기검증 — 점수가 이 값 이상일 때만 2차 확인 호출을 붙인다.
    # 0으로 두면 비활성(정기 평가·정상 통화에서는 어차피 호출되지 않는다).
    verify_threshold: int = 75

    # assessment_partial(점수 선송신) 사용 여부 — 체감 지연 제거
    partial_assessment: bool = True

    # 세션당 동시 진행 평가를 1건으로 제한하고, 낮은 우선순위 요청은 superseded로 회신
    single_flight_evaluation: bool = True


@lru_cache
def get_settings() -> Settings:
    return Settings()
