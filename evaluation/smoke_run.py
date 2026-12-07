"""Chạy thử runner eval trên vài câu golden theo id (không chấm judge): python -m evaluation.smoke_run --ids g098,g111.

Cần stack eval đã `init`/`reset` và chạy. Tốn một ít tiền LLM (OpenRouter). Không in vé, token hay mật khẩu.
"""
import argparse
import dataclasses
import json
import sys
from pathlib import Path

from evaluation.stack.stack_env import apply_rag_env

DEFAULT_OUT = Path(__file__).parent / ".cache" / "smoke-run.json"


def _describe(call: dict) -> str:
    args = json.dumps(call["input_parameters"], ensure_ascii=False)
    status = {True: "ok", False: f"LOI({call['error']})", None: "-"}[call["ok"]]
    return f"{call['name']}({args}) -> {status}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Chạy thử runner eval trên vài câu golden")
    parser.add_argument("--ids", required=True, help="id golden, cách nhau bằng dấu phẩy (vd g098,g111)")
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    apply_rag_env()  # phải chạy trước mọi import module `rag.*`

    from evaluation.eval_runner import EvalRunner
    from evaluation.golden_dataset import load_dataset
    from evaluation.tool_ticket import TicketSource
    from rag.corpus.qdrant_corpus_store import create_client
    from rag.retrieval.rag_pipeline import RagPipeline
    from rag.retrieval.text_embedder import TextEmbedder
    from rag.settings.settings_loader import load_settings

    settings = load_settings(args.config)
    by_id = {(g.additional_metadata or {}).get("id"): g for g in load_dataset(args.dataset or Path(settings.evaluation.dataset))}
    wanted = [i.strip() for i in args.ids.split(",") if i.strip()]
    missing = [i for i in wanted if i not in by_id]
    if missing:
        raise SystemExit(f"Không có id trong dataset: {', '.join(missing)}")

    tickets = TicketSource.from_stack_env()  # đăng nhập trước khi nạp model embedding: sai mật khẩu báo lỗi ngay
    runner = EvalRunner(RagPipeline(create_client(), TextEmbedder(), settings), settings, tickets)
    saved = {}
    for golden_id in wanted:
        result = runner.run(by_id[golden_id])
        saved[golden_id] = dataclasses.asdict(result)
        tokens = sum((u.get("inputTokens") or 0) + (u.get("outputTokens") or 0) for u in result.usage)
        print(f"== {golden_id}: latency={result.latency_s:.1f}s, tokens={tokens}, "
              f"tra_loi={len(result.actual_output)} ky tu, ngu_canh={len(result.retrieval_context)} doan, "
              f"doc_ids={len(result.doc_ids)}, loi={result.error or 'khong'}")
        for call in result.tools_called:
            print(f"   {_describe(call)}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(saved, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Da ghi {args.out}")
    sys.exit(0)


if __name__ == "__main__":
    main()
