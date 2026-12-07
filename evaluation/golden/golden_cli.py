"""CLI golden dataset (PHA-81): python -m evaluation.golden.golden_cli <lệnh> (chạy từ gốc repo).

Lệnh (theo thứ tự):
  sample [--force]                       Lấy chunk từ Qdrant eval làm context (stack eval đã reset).
  synthesize [--force] [--group G --extra N]
                                         Sinh nháp câu kiến thức bằng Synthesizer (tốn tiền OpenRouter).
  assemble [--force]                     Gộp câu sinh + câu viết tay thành hai file nháp YAML để duyệt.
  freeze                                 Kiểm nháp đã duyệt, ghi evaluation/datasets/*-v1.json + manifest.
"""
from __future__ import annotations

import argparse
import logging
import sys

from evaluation.stack.stack_env import apply_rag_env


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="golden_cli", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sample = sub.add_parser("sample", help="Lấy context từ Qdrant eval")
    sample.add_argument("--force", action="store_true", help="Ghi đè drafts/contexts.json")
    synth = sub.add_parser("synthesize", help="Sinh nháp câu kiến thức")
    synth.add_argument("--force", action="store_true", help="Sinh lại (toàn bộ, hoặc chỉ --group) và ghi đè")
    synth.add_argument("--group", help="Chỉ một nhóm")
    synth.add_argument("--extra", type=int, default=0, help="Sinh bù N context chưa dùng của --group")
    synth.add_argument("--split", choices=["golden", "holdout"], default="golden", help="Phía cần sinh bù")
    synth.add_argument("--quota", type=int, default=None,
                       help="Chỉ lấy context từ quota này của --group (assemble in sẵn số quota còn thiếu)")
    assemble = sub.add_parser("assemble", help="Gộp thành file nháp để duyệt")
    assemble.add_argument("--force", action="store_true", help="Ghi đè file nháp (mất phần đã sửa)")
    sub.add_parser("freeze", help="Đóng băng golden-v1 + holdout")
    return parser


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):  # console Windows mặc định không in được tiếng Việt
        stream.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args(argv)
    if args.command in ("sample", "synthesize"):
        apply_rag_env()  # trỏ RAG vào Qdrant eval; phải chạy trước mọi import module `rag.*`

    from evaluation.golden.golden_group_plan import load_group_plan

    plan = load_group_plan()
    if args.command == "sample":
        from evaluation.golden.sample_golden_contexts import run_sample
        run_sample(plan, args.force)
    elif args.command == "synthesize":
        from evaluation.golden.synthesize_knowledge_goldens import run_synthesize
        run_synthesize(plan, args.force, args.group, args.extra, args.split, args.quota)
    elif args.command == "assemble":
        from evaluation.golden.assemble_golden_draft import run_assemble
        run_assemble(plan, args.force)
    else:
        from evaluation.golden.freeze_golden_dataset import run_freeze
        run_freeze(plan)
    return 0


if __name__ == "__main__":
    sys.exit(main())
