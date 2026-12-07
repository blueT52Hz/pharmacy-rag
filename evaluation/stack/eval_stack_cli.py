"""CLI điều phối stack eval: python -m evaluation.stack.eval_stack_cli <lệnh>.

Lệnh:
  prepare-leaflets --csv F Tách mục tờ HDSD từ CSV thành leaflet-source (offline, chạy trước export).
  export-production --yes  Export danh mục fixture từ DB production (chỉ SELECT qua SSH).
  probe-production --yes   Đếm thuốc theo nhiều tiêu chí (chỉ SELECT).
  init [--no-corpus] Dựng DB + (trừ --no-corpus) Qdrant từ fixture-v1, tạo database mẫu.
  snapshot-corpus    Dựng corpus từ DB fixture (script ts-node trong container backend).
  write-manifest     Ghi fixture-v1/manifest.json (số dòng, checksum, embedding).
  reset              Đưa Postgres + Qdrant về đúng fixture-v1 (chạy trước mỗi lần eval).
"""

from __future__ import annotations

import argparse
import sys

from evaluation.stack.stack_env import apply_rag_env, compose, load_stack_env


def _fail_on(problems: list[str], title: str) -> None:
    if problems:
        raise SystemExit(f"{title}:\n  " + "\n  ".join(problems))


def _cmd_export_production(args: argparse.Namespace) -> None:
    from evaluation.stack.export_fixture_from_production import export_production

    env = load_stack_env()
    host = env.get("EVAL_EXPORT_SSH_HOST", "(chưa đặt)")
    # Đồng ý tường minh bằng cờ --yes (không dùng input(): shell không tương tác sẽ không trả lời được).
    if not args.yes:
        raise SystemExit(
            f"Lệnh này SSH vào {host} và chạy các câu SELECT trên DB production (chỉ đọc).\n"
            "Chạy lại với --yes để xác nhận."
        )
    export_production(env)


def _cmd_prepare_leaflets(args: argparse.Namespace) -> None:
    from pathlib import Path

    from evaluation.stack.prepare_leaflet_fields_from_csv import prepare_leaflet_source

    prepare_leaflet_source(Path(args.csv))


def _cmd_probe_production(args: argparse.Namespace) -> None:
    from evaluation.stack.probe_production_drug_counts import probe_production

    env = load_stack_env()
    if not args.yes:
        raise SystemExit(
            f"Lệnh này SSH vào {env.get('EVAL_EXPORT_SSH_HOST', '(chưa đặt)')} và chỉ chạy SELECT đếm.\n"
            "Chạy lại với --yes để xác nhận."
        )
    probe_production(env)


def _cmd_init(args: argparse.Namespace) -> None:
    from evaluation.stack import fixture_manifest as manifest
    from evaluation.stack import index_fixture_corpus_into_qdrant as qdrant_index
    from evaluation.stack import load_fixture_into_postgres as loader

    compose("up", "-d", "--wait", "postgres")
    compose("up", "-d", "qdrant")
    counts = loader.build_database()
    if not args.no_corpus:
        _fail_on(manifest.verify_checksums(), "File fixture lệch manifest")
        _fail_on(manifest.verify_row_counts(counts), "Số dòng sau khi nạp lệch manifest")
    loader.snapshot_template()
    if not args.no_corpus:
        qdrant_index.wait_qdrant_ready()
        points = qdrant_index.index_bundle(qdrant_index.ensure_vector_bundle())
        print(f"Qdrant: {points} point")
    compose("up", "-d", "backend")
    loader.wait_backend_ready(loader.backend_port())
    print("init xong.")


def _cmd_snapshot_corpus(_args: argparse.Namespace) -> None:
    from evaluation.stack import load_fixture_into_postgres as loader

    compose("up", "-d", "--wait", "postgres")
    # Dựng lại từ bản mẫu để corpus không phản ánh dữ liệu đã bị chạm sau init (backend bật lại trong hàm này).
    loader.restore_from_template()
    compose(
        "exec", "-T", "backend",
        "npx", "ts-node", "-T", "-r", "tsconfig-paths/register", "eval/build_fixture_corpus.ts",
    )


def _cmd_write_manifest(_args: argparse.Namespace) -> None:
    from evaluation.stack import fixture_manifest as manifest
    from evaluation.stack import load_fixture_into_postgres as loader

    compose("up", "-d", "--wait", "postgres")
    loader.restore_from_template()  # đếm trên bản sạch từ database mẫu, không phải DB đã bị chạm
    manifest.write_manifest(loader.count_fixture_rows())
    print(f"Đã ghi {manifest.MANIFEST_PATH}")


def _cmd_reset(_args: argparse.Namespace) -> None:
    from evaluation.stack import fixture_manifest as manifest
    from evaluation.stack import index_fixture_corpus_into_qdrant as qdrant_index
    from evaluation.stack import load_fixture_into_postgres as loader

    compose("up", "-d", "--wait", "postgres")
    compose("up", "-d", "qdrant")
    loader.restore_from_template(require_current_fixture=True)
    _fail_on(manifest.verify_row_counts(loader.count_fixture_rows()), "Số dòng sau reset lệch manifest")
    qdrant_index.wait_qdrant_ready()
    if qdrant_index.qdrant_matches_fixture():
        print("Qdrant đã đúng fixture, giữ nguyên.")
    else:
        points = qdrant_index.index_bundle(qdrant_index.ensure_vector_bundle())
        print(f"Đã nạp lại Qdrant: {points} point")
    print("reset xong.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="eval_stack_cli", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    export = sub.add_parser("export-production", help="Export danh mục fixture từ production (chỉ SELECT)")
    export.add_argument("--yes", action="store_true", help="Xác nhận được SSH vào production (chỉ đọc)")
    prep = sub.add_parser("prepare-leaflets", help="Tách mục tờ HDSD từ CSV, ghi leaflet-source (offline)")
    prep.add_argument("--csv", required=True, help="Đường dẫn file CSV tờ HDSD (Tên thuốc, Số đăng ký, machineText, rawText)")
    probe = sub.add_parser("probe-production", help="Đếm thuốc theo nhiều tiêu chí tờ HDSD (chỉ SELECT)")
    probe.add_argument("--yes", action="store_true", help="Xác nhận được SSH vào production (chỉ đọc)")
    init = sub.add_parser("init", help="Dựng DB và Qdrant từ fixture-v1, tạo database mẫu")
    init.add_argument("--no-corpus", action="store_true", help="Chỉ dựng DB (dùng trước khi chụp corpus)")
    sub.add_parser("snapshot-corpus", help="Dựng corpus từ DB fixture")
    sub.add_parser("write-manifest", help="Ghi manifest.json")
    sub.add_parser("reset", help="Đưa Postgres + Qdrant về đúng fixture-v1")
    return parser


_HANDLERS = {
    "export-production": _cmd_export_production,
    "prepare-leaflets": _cmd_prepare_leaflets,
    "probe-production": _cmd_probe_production,
    "init": _cmd_init,
    "snapshot-corpus": _cmd_snapshot_corpus,
    "write-manifest": _cmd_write_manifest,
    "reset": _cmd_reset,
}


def main(argv: list[str] | None = None) -> int:
    # Console Windows mặc định cp1252 không in được tiếng Việt.
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    apply_rag_env()  # phải chạy trước mọi import module `rag.*`
    _HANDLERS[args.command](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
