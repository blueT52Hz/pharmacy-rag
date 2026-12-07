"""Đẩy lại các spool MLflow còn dở: python -m evaluation.mlflow_replay [--dir <spool>] [--all] (từ gốc dự án).

Exit 0: không còn spool dở. 1: còn. 2: server không tới được. Không in tài khoản hay URI.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from evaluation.mlflow_env import CircuitBreaker, apply_fast_fail_env, load_mlflow_env, probe_health, tracking_uri


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Đẩy lại spool MLflow còn dở lên server")
    parser.add_argument("--dir", type=Path, default=None, help="chỉ đẩy một thư mục spool")
    parser.add_argument("--all", action="store_true", help="đẩy mọi spool còn dở (mặc định khi không có --dir)")
    args = parser.parse_args()
    load_mlflow_env()
    apply_fast_fail_env()
    uri = tracking_uri()
    if not uri:
        print("Chưa có MLFLOW_TRACKING_URI (đặt trong evaluation/stack/.env hoặc .env gốc).")
        sys.exit(2)
    if not probe_health(uri):
        print("Không tới được MLflow server (sai địa chỉ, sai tài khoản hoặc server đang tắt). Thử lại sau.")
        sys.exit(2)

    from evaluation.mlflow_uploader import pending_spools, unfinished_spools, upload_spool

    breaker = CircuitBreaker()
    stale = unfinished_spools()
    if stale and not args.dir:
        print(f"Có {len(stale)} spool chưa chốt (tiến trình bị ngắt giữa chừng), không tự đẩy; xem "
              f"evaluation/.cache/mlflow-spool/. Muốn đẩy thủ công: --dir <spool>.")
    targets = [args.dir] if args.dir else pending_spools()
    if not targets:
        print("Không có spool nào cần đẩy.")
        return
    remaining = 0
    for spool in targets:
        outcome = upload_spool(spool, breaker)
        print(f"{Path(spool).name}: {outcome['status']} run_id={outcome['run_id']}")
        remaining += outcome["status"] != "uploaded"
    sys.exit(1 if remaining else 0)


if __name__ == "__main__":
    main()
