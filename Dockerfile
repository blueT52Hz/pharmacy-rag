# RAG baseline cho BE gọi: GET /info, POST /chat (SSE).
# Biến môi trường không nằm trong image: docker compose đọc từ .env của repo này (env_file).
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# torch bản CPU trước, để sentence-transformers không kéo bản CUDA (vài GB).
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt ./
RUN pip install -r requirements.txt

# Gồm data/tap-mau-thuoc.csv và chỉ mục dựng sẵn storage/tap-mau-thuoc/.
COPY . .

ENV RAG_API_HOST=0.0.0.0 \
    RAG_API_PORT=8790
EXPOSE 8790
CMD ["python", "api.py"]
