# MLflow server trên VPS (PHA-85)

Chỗ lưu và xem kết quả eval chung của `pharmacy-rag`, truy cập từ bất kỳ đâu qua `https://mlflow.nhathuocso.site` (HTTPS + xác thực). Nhận kết quả eval offline, và trace câu hỏi thật của chatbot khi RAG bật `RAG_CHAT_TRACE` (experiment `pharmacy-rag-chat`, xem mục "Trace chatbot").

| Thành phần | Chỗ nằm |
|---|---|
| MLflow server | compose project riêng `pharmacy-mlflow` (file `docker-compose.yml` ở thư mục này), nghe `127.0.0.1:5000` |
| Backend store | database `mlflow` (role `mlflow`) trong Postgres có sẵn của stack `pharmacy` |
| Artifact | bucket `mlflow-artifacts` trong MinIO có sẵn, server làm proxy (`--serve-artifacts`) |
| Cổng vào | nginx trên host, `auth_basic` + cert certbot |

Không đụng database `pharmacy`, các bucket hiện có, và compose chính `~/pharmacy/docker`. Mọi file chép từ repo, không sửa tay trên VPS ngoài `.env` và htpasswd.

## Điều kiện trước

- A record `mlflow.nhathuocso.site` -> `34.142.236.85` đã có (certbot cần).
- Stack `pharmacy` đang chạy (service `postgres`, `minio`, network `pharmacy_default`).
- Quyền `sudo` cho nginx/certbot (user `team_dev` dùng được `sudo -n`).

## Triển khai

1. Chép thư mục `deploy/mlflow/` lên `~/pharmacy/mlflow/`. Tạo `.env`:
   ```
   cd ~/pharmacy/mlflow && cp .env.example .env && chmod 600 .env
   ```
   Điền các biến (xem chú thích trong file). `POSTGRES_SUPER_*` lấy từ `.env` của backend, `MINIO_ROOT_*` từ `~/pharmacy/docker/.env`. Mật khẩu DB chỉ chữ và số (>= 16 ký tự). `MLFLOW_S3_ACCESS_KEY` phải khác mọi access key khác của stack.
2. Init database và bucket (chạy lại nhiều lần được):
   ```
   docker compose --profile init run --rm mlflow-db-init
   docker compose --profile init run --rm mlflow-minio-init
   ```
3. Build và chạy server (chỉ service `mlflow`, không `up` cả stack):
   ```
   docker compose up -d --build mlflow
   ```
4. Tạo tài khoản đăng nhập (htpasswd, không cần cài thêm gói):
   ```
   printf '<tên-user>:%s\n' "$(openssl passwd -apr1)" | sudo tee /etc/nginx/mlflow.htpasswd >/dev/null
   sudo chgrp www-data /etc/nginx/mlflow.htpasswd && sudo chmod 640 /etc/nginx/mlflow.htpasswd
   ```
   Thêm user thứ hai: `... | sudo tee -a`.
5. Nginx, 2 pha (cert phải có trước khi dùng file cấu hình đầy đủ):
   ```
   # Pha 1: block 80 tạm để certbot xác thực
   echo 'server { listen 80; server_name mlflow.nhathuocso.site; return 404; }' | sudo tee /etc/nginx/sites-available/mlflow.nhathuocso.site.conf
   sudo ln -sf /etc/nginx/sites-available/mlflow.nhathuocso.site.conf /etc/nginx/sites-enabled/
   sudo nginx -t && sudo systemctl reload nginx
   sudo certbot certonly --nginx -d mlflow.nhathuocso.site
   # Pha 2: file cấu hình đầy đủ (có auth_basic)
   sudo cp nginx-mlflow.nhathuocso.site.conf /etc/nginx/sites-available/mlflow.nhathuocso.site.conf
   sudo nginx -t && sudo systemctl reload nginx
   ```
6. Kiểm tra:
   - `docker compose ps` thấy `mlflow` healthy.
   - `curl -s -o /dev/null -w '%{http_code}\n' https://mlflow.nhathuocso.site/` trả `401` (chưa đăng nhập).
   - `curl -u <user> https://mlflow.nhathuocso.site/health` trả `OK`.
   - Từ máy khác, thử chạy một run nhỏ với `MLFLOW_TRACKING_URI` (xem README gốc) rồi mở UI xem run và artifact.
   - Database và bucket có thật: `docker exec pharmacy-postgres-1 psql -U <superuser> -c '\l'` thấy `mlflow`; `docker run --rm --network pharmacy_default --entrypoint /bin/sh "$MINIO_IMAGE" -c 'mc alias set l http://minio:9000 <root-user> <root-pass> >/dev/null && mc ls l'` thấy `mlflow-artifacts`.
   - **Mở UI bằng trình duyệt**, vào một experiment và xem danh sách run hiện ra. Runner Python không gửi header `Origin` nên kiểm tra bằng runner không bắt được lỗi CORS của UI.
   - Nếu 403 "Invalid Host header": `MLFLOW_DOMAIN` trong `.env` không khớp domain đang truy cập. Nếu 403 "Cross-origin request blocked": kiểm tra `MLFLOW_SERVER_CORS_ALLOWED_ORIGINS` (phải đúng `https://<domain>`, không có `/` cuối).
   - Đối chiếu một lần lúc deploy: `docker compose run --rm --entrypoint mlflow mlflow server --help` phải có `--serve-artifacts`, `--artifacts-destination`, `--workers`. (Biến `MLFLOW_BACKEND_STORE_URI` không hiện trong help 3.18 nhưng vẫn hoạt động; URI phải là `postgresql+psycopg2://`.)
   - RAM lúc rảnh ~550MiB (2 workers). Nếu `docker stats` báo >1GiB hoặc container bị OOM-kill: kiểm tra `MLFLOW_SERVER_ENABLE_JOB_EXECUTION=false` còn trong compose (bật lại sẽ thêm ~1.5GiB do job runner).

## Trace chatbot

Bật: thêm vào `.env` của RAG (không phải `.env` ở thư mục này) rồi build lại service `rag`:

```
RAG_CHAT_TRACE=true
MLFLOW_TRACKING_URI=https://mlflow.nhathuocso.site
MLFLOW_TRACKING_USERNAME=<tên-user htpasswd>
MLFLOW_TRACKING_PASSWORD=<mật khẩu>
```

Tắt: `RAG_CHAT_TRACE=false`.

Dữ liệu:
- Được che: kết quả công cụ hồ sơ khách; số điện thoại và email; ở lượt đang xem hồ sơ khách thì cả câu trả lời, tham số và kết quả mọi công cụ.
- Span `llm` ghi toàn bộ prompt (system prompt, **lịch sử chat**, kết quả công cụ), model và token; lượt đang xem hồ sơ khách thì ẩn cả prompt.
- Khi bật Jev: span `router` (quyết định, xác suất, ngưỡng) và `context_grade` (điểm từng đoạn, giữ hay loại), kèm model, token, chi phí; lượt đang xem hồ sơ khách ẩn nguồn và mục của đoạn.
- Không ghi: người hỏi.
- **Không che được:** tên khách hay bệnh sử gõ tay vào câu hỏi; câu trả lời ở lượt không còn đính khách nhưng nhắc lại từ lịch sử chat.

Ai có tài khoản MLflow đều đọc được các trace này.

Giữ 30 ngày. Cron hằng ngày (`crontab -e`, sau khi chép `delete-old-chat-traces.py` lên `~/pharmacy/mlflow/`):

```
30 3 * * * cd ~/pharmacy/mlflow && docker compose exec -T -e MLFLOW_TRACKING_URI=http://127.0.0.1:5000 mlflow python - < delete-old-chat-traces.py >> ~/pharmacy/mlflow/cleanup.log 2>&1
```

Địa chỉ `127.0.0.1:*` đã nằm trong `MLFLOW_SERVER_ALLOWED_HOSTS` của compose.

## Backup

Chạy cùng lúc với `pg_dump` trước mỗi release (chưa có cron):

```
cd ~/pharmacy/mlflow && ./backup-mlflow.sh
```

Ra `~/pharmacy/backups/mlflow-db-<UTC>.dump` (snapshot, `pg_restore`) và `~/pharmacy/backups/mlflow-artifacts-mirror/` (bản mirror duy nhất, cập nhật tại chỗ).

Khôi phục DB: `docker exec -i pharmacy-postgres-1 pg_restore -U <superuser> -d mlflow --clean --if-exists < <file>.dump`.

## Rollback

App không bị ảnh hưởng. Gỡ theo thứ tự:

1. `cd ~/pharmacy/mlflow && docker compose down`
2. Nginx: `sudo rm /etc/nginx/sites-enabled/mlflow.nhathuocso.site.conf && sudo nginx -t && sudo systemctl reload nginx`
3. (Tùy chọn, mất dữ liệu eval) xóa database và bucket: `DROP DATABASE mlflow; DROP ROLE mlflow;` qua psql bằng superuser; `mc rb --force local/mlflow-artifacts` và gỡ user/policy `mlflow-artifacts-app` trong MinIO.

## Bảo mật

- Không đưa `.env` và htpasswd vào git. `.env` quyền 600.
- Không mở cổng 5000 ra ngoài: compose chỉ publish `127.0.0.1`.
- Access key S3 của MLflow phải khác mọi key khác: `mc admin user add` trên tên đã có sẽ đổi mật khẩu user đó.
- Mất file htpasswd thì nginx trả lỗi 500 (đóng), không cho qua không xác thực.

## Phiên bản

Ghim `mlflow==3.18.0` (Dockerfile). Khi nâng bản, đối chiếu `docker compose run --rm --entrypoint mlflow mlflow server --help` với các cờ đang dùng: `--serve-artifacts`, `--artifacts-destination`, biến `MLFLOW_SERVER_ALLOWED_HOSTS`. Middleware chặn Host cần server FastAPI/uvicorn (mặc định từ MLflow 3.5).
