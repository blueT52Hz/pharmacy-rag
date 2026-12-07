#!/usr/bin/env bash
# Backup MLflow (PHA-85): database `mlflow` + bucket artifact. Chạy tay trên VPS, từ thư mục deploy/mlflow,
# cùng lúc với pg_dump trước mỗi release (chưa có cron).
#   - DB: snapshot theo thời gian, định dạng custom (pg_dump -Fc): ~/pharmacy/backups/mlflow-db-<UTC>.dump
#   - Artifact: một bản mirror duy nhất, cập nhật tại chỗ: ~/pharmacy/backups/mlflow-artifacts-mirror/
#     Không dùng `--remove`: bucket lỡ bị xóa/tạo lại rỗng thì bản mirror vẫn còn để khôi phục.
set -euo pipefail

cd "$(dirname "$0")"

# Đọc từng khóa cần dùng từ .env, không `source` (secret có ký tự đặc biệt sẽ bị shell hiểu sai).
env_get() {
  local value
  value="$(grep -E "^$1=" .env | head -n1 | cut -d= -f2-)"
  [ -n "$value" ] || { echo "Thiếu $1 trong .env" >&2; exit 1; }
  printf '%s' "$value"
}
POSTGRES_SUPER_USER="$(env_get POSTGRES_SUPER_USER)"
MINIO_IMAGE="$(env_get MINIO_IMAGE)"
MLFLOW_S3_ACCESS_KEY="$(env_get MLFLOW_S3_ACCESS_KEY)"
MLFLOW_S3_SECRET_KEY="$(env_get MLFLOW_S3_SECRET_KEY)"
export MLFLOW_S3_ACCESS_KEY MLFLOW_S3_SECRET_KEY

BACKUP_DIR="${BACKUP_DIR:-$HOME/pharmacy/backups}"
PG_CONTAINER="${PG_CONTAINER:-pharmacy-postgres-1}"
mkdir -p "$BACKUP_DIR"

# 1. Database. pg_dump chạy trong container postgres (socket nội bộ, superuser). Ghi ra file tạm rồi mới đổi tên,
#    để lần dump lỗi giữa chừng không để lại file .dump dở trông như hợp lệ.
db_file="$BACKUP_DIR/mlflow-db-$(date -u +%Y%m%d-%H%M%S).dump"
trap 'rm -f "$db_file.tmp"' EXIT
docker exec "$PG_CONTAINER" pg_dump -U "$POSTGRES_SUPER_USER" -Fc mlflow > "$db_file.tmp"
[ -s "$db_file.tmp" ] || { echo "Backup DB rỗng" >&2; exit 1; }
mv "$db_file.tmp" "$db_file"
echo "DB: $db_file"

# 2. Artifact: mirror bucket mlflow-artifacts bằng user MinIO của MLflow (đủ quyền đọc).
#    `-e VAR` không kèm giá trị để secret không hiện trong tham số lệnh. Chạy bằng user hiện tại để thư mục
#    mirror thuộc về bạn (không phải root).
docker run --rm --network pharmacy_default \
  --user "$(id -u):$(id -g)" -e MC_CONFIG_DIR=/tmp/.mc \
  -v "$BACKUP_DIR:/backup" \
  -e MLFLOW_S3_ACCESS_KEY -e MLFLOW_S3_SECRET_KEY \
  --entrypoint /bin/sh "$MINIO_IMAGE" -ec '
    mc alias set local http://minio:9000 "$MLFLOW_S3_ACCESS_KEY" "$MLFLOW_S3_SECRET_KEY" >/dev/null
    mc mirror --overwrite local/mlflow-artifacts /backup/mlflow-artifacts-mirror
  '
echo "Artifact: $BACKUP_DIR/mlflow-artifacts-mirror"
