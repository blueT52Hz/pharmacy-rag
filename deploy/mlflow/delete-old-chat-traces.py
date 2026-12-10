"""Xóa trace chatbot cũ hơn 30 ngày. Chạy trong container MLflow bằng cron, xem README.md."""
import time

from mlflow import MlflowClient

EXPERIMENT_NAME = "pharmacy-rag-chat"  # khớp rag/chat/chat_tracer.py
RETENTION_DAYS = 30


def main() -> None:
    client = MlflowClient()
    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    if experiment is None:
        print(f"Chưa có experiment {EXPERIMENT_NAME}")
        return
    cutoff_ms = int((time.time() - RETENTION_DAYS * 86400) * 1000)
    total = 0
    # Server có thể giới hạn số trace mỗi lần xóa: lặp tới khi không còn.
    while deleted := client.delete_traces(experiment.experiment_id, max_timestamp_millis=cutoff_ms):
        total += deleted
    print(f"Đã xóa {total} trace cũ hơn {RETENTION_DAYS} ngày")


if __name__ == "__main__":
    main()
