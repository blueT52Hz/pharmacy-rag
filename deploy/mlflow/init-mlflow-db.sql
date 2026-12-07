-- Tạo role + database `mlflow` riêng cho MLflow (PHA-85). Chạy bằng superuser, kết nối vào database `postgres`.
-- Chạy lại nhiều lần được: role/database có rồi thì bỏ qua, mật khẩu role luôn được cập nhật theo .env.
-- Không đụng database `pharmacy` của app. Cần psql >= 15 (\getenv); image postgres:16-alpine đủ.
\set ON_ERROR_STOP on

-- Lấy mật khẩu từ biến môi trường để không lộ trong tham số dòng lệnh.
\getenv pw MLFLOW_DB_PASSWORD

SELECT format('CREATE ROLE mlflow LOGIN PASSWORD %L', :'pw')
WHERE NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'mlflow') \gexec

SELECT format('ALTER ROLE mlflow LOGIN PASSWORD %L', :'pw') \gexec

SELECT 'CREATE DATABASE mlflow OWNER mlflow'
WHERE NOT EXISTS (SELECT 1 FROM pg_database WHERE datname = 'mlflow') \gexec

-- Role khác (kể cả của app) không được kết nối vào database mlflow.
REVOKE ALL ON DATABASE mlflow FROM PUBLIC;
