FROM python:3.11-slim

WORKDIR /app

# 의존성 먼저 설치 (레이어 캐시 활용)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 애플리케이션 코드 + RAG 지식문서
COPY app ./app
COPY knowledge ./knowledge

# ChromaDB 영속 데이터는 볼륨으로 (docker-compose.yml 참고)
ENV CHROMA_DIR=/data/chroma \
    KNOWLEDGE_DIR=/app/knowledge

EXPOSE 8400

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8400"]
