# Image MLflow server cho VPS (PHA-85).
# Ghim phiên bản để lần build sau không tự đổi hành vi. Đổi bản thì đối chiếu `mlflow server --help`.
FROM python:3.12-slim

# psycopg2-binary: driver Postgres cho backend store. boto3: ghi artifact vào MinIO (S3).
RUN pip install --no-cache-dir \
    mlflow==3.18.0 \
    psycopg2-binary==2.9.13 \
    boto3==1.44.19

# Chạy bằng user thường, không dùng root.
RUN useradd --create-home --uid 10001 mlflow
USER mlflow
WORKDIR /home/mlflow

EXPOSE 5000
# Không đặt CMD: lệnh `mlflow server ...` nằm trong docker-compose.yml.
