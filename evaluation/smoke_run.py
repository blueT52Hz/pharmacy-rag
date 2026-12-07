"""Chạy thử runner eval trên vài câu golden theo id: python -m evaluation.smoke_run --ids g083,g096 [--score].

Mặc định chỉ chạy runner (không chấm judge). `--score` chấm thêm bằng bộ metric DeepEval (PHA-83).
Cần stack eval đã `init`/`reset` và chạy. Tốn tiền LLM (OpenRouter). Không in vé, token hay mật khẩu.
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


def _score(settings, runner, by_id: dict, results: dict, consistency_runs: int) -> dict:
    """Chấm bằng bộ metric PHA-83 cho đúng các câu đã chạy; in điểm từng câu + tổng hợp + phi chức năng."""
    from evaluation.consistency_check import run_consistency
    from evaluation.deepeval_metric_runner import score_items
    from evaluation.nonfunctional_metrics import nonfunctional_summary
    from evaluation.run_eval import _key_facts_scorer

    key_facts_fn = _key_facts_scorer(settings, repr(settings))
    scored = score_items([(by_id[i], r) for i, r in results.items()], settings, key_facts_fn)
    for item in scored["metrics_by_item"]:
        cells = ", ".join(f"{m}={'LOI' if s['score'] is None else format(s['score'], '.2f')}" for m, s in item["scores"].items())
        print(f"-- {item['id']} [{item['kind']}] {cells}")
    for metric, cell in scored["metrics_summary"]["by_metric"].items():
        mean = "-" if cell["mean"] is None else f"{cell['mean']:.2f}"
        print(f"   {metric}: mean={mean} n={cell['n']} judge_errors={cell['judge_errors']}")
    nonfunctional = nonfunctional_summary(list(results.values()))
    print("   phi chuc nang:", json.dumps(nonfunctional, ensure_ascii=False))
    consistency = None
    if consistency_runs > 1:
        consistency = run_consistency(runner, [by_id[i] for i in results], results, consistency_runs,
                                      len(results), key_facts_fn)
        print("   consistency:", json.dumps(consistency, ensure_ascii=False))
    return {**scored, "nonfunctional": nonfunctional, "consistency": consistency}


def main() -> None:
    parser = argparse.ArgumentParser(description="Chạy thử runner eval trên vài câu golden")
    parser.add_argument("--score", action="store_true", help="chấm bằng bộ metric DeepEval (tốn tiền judge)")
    parser.add_argument("--consistency-runs", type=int, default=1,
                        help="với --score: chạy lại mỗi câu N lần để đo Consistency (1 = tắt)")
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
    if args.score:
        from evaluation.judge_guard import assert_judge_differs
        assert_judge_differs(settings)  # chặn trước khi tốn tiền
    by_id = {(g.additional_metadata or {}).get("id"): g for g in load_dataset(args.dataset or Path(settings.evaluation.dataset))}
    wanted = [i.strip() for i in args.ids.split(",") if i.strip()]
    missing = [i for i in wanted if i not in by_id]
    if missing:
        raise SystemExit(f"Không có id trong dataset: {', '.join(missing)}")

    tickets = TicketSource.from_stack_env()  # đăng nhập trước khi nạp model embedding: sai mật khẩu báo lỗi ngay
    runner = EvalRunner(RagPipeline(create_client(), TextEmbedder(), settings), settings, tickets)
    saved = {}
    results = {}
    for golden_id in wanted:
        result = runner.run(by_id[golden_id])
        results[golden_id] = result
        saved[golden_id] = dataclasses.asdict(result)
        tokens = sum((u.get("inputTokens") or 0) + (u.get("outputTokens") or 0) for u in result.usage)
        print(f"== {golden_id}: latency={result.latency_s:.1f}s, tokens={tokens}, "
              f"tra_loi={len(result.actual_output)} ky tu, ngu_canh={len(result.retrieval_context)} doan, "
              f"doc_ids={len(result.doc_ids)}, loi={result.error or 'khong'}")
        for call in result.tools_called:
            print(f"   {_describe(call)}")
    if args.score:
        saved["_scoring"] = _score(settings, runner, by_id, results, args.consistency_runs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(saved, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Da ghi {args.out}")
    sys.exit(0)


if __name__ == "__main__":
    main()
