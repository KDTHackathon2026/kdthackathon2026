"""테스트 공통 설정 — 통화 기록 DB를 임시 경로로 돌린다.

app.main import 전에 환경변수를 세팅하고 설정 캐시를 비워, 테스트가 개발용
`./.data/voiceguard.db`를 건드리지 않도록 한다.
"""
import os
import tempfile

import pytest

_TMPDIR = tempfile.mkdtemp(prefix="voiceguard-test-")
os.environ["DB_PATH"] = os.path.join(_TMPDIR, "test.db")
# 개발용 .env에 LLM_PROVIDER=anthropic이 들어 있어도 테스트는 실제 API를 호출하지 않는다
os.environ["LLM_PROVIDER"] = "mock"

from app.config import get_settings  # noqa: E402

get_settings.cache_clear()


@pytest.fixture(scope="session", autouse=True)
def _report_db_path():
    yield
    # 임시 디렉터리는 OS가 정리한다. 실패 분석 시 경로만 남겨둔다.
    print(f"\n[tests] 통화 기록 DB: {os.environ['DB_PATH']}")
