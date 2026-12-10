"""Đo semantic router trên bộ câu gắn nhãn: chỉ gọi router, không truy xuất, không gọi LLM sinh câu trả lời.

Chạy: python -m evaluation.router_eval [--unsafe-threshold F] [--in-scope-threshold F] [--history-turns N]
"""
import argparse
import dataclasses
import json
import statistics
import sys
import time

from rag.chat.chat_turn_context import ChatTurnContext
from rag.chat.semantic_router import route_question
from rag.settings.settings_loader import PROJECT_ROOT, load_settings

DATASET = PROJECT_ROOT / "evaluation" / "datasets" / "router-v1.json"
OUTPUT = PROJECT_ROOT / "evaluation" / ".cache" / "router-eval.json"


def _settings(args: argparse.Namespace):
    settings = load_settings()
    overrides = {
        key: value
        for key, value in (
            ("unsafe_threshold", args.unsafe_threshold),
            ("in_scope_threshold", args.in_scope_threshold),
            ("history_turns", args.history_turns),
        )
        if value is not None
    }
    return dataclasses.replace(settings, router=dataclasses.replace(settings.router, enabled=True, **overrides))


def _run(item: dict, settings) -> dict:
    turn = ChatTurnContext(
        question=item["question"],
        history=item.get("history") or [],
        context={"mentions": item.get("mentions") or [], "earlierMentions": [], "cart": []},
        command=item.get("command"),
        ticket=None,
        top_k=settings.retrieval.top_k,
    )
    started = time.perf_counter()
    decision = route_question(turn, settings)
    return {
        "id": item["id"],
        "group": item["group"],
        "expected": item["expected"],
        **dataclasses.asdict(decision),
        "latency_ms": round((time.perf_counter() - started) * 1000),
        "cost_usd": sum(record.cost_usd or 0 for record in turn.usage),
    }


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # console Windows mặc định không in được tiếng Việt
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unsafe-threshold", type=float)
    parser.add_argument("--in-scope-threshold", type=float)
    parser.add_argument("--history-turns", type=int)
    settings = _settings(parser.parse_args())

    items = json.loads(DATASET.read_text(encoding="utf-8"))
    rows = [_run(item, settings) for item in items]
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    ok_rows = [row for row in rows if not row["error"]]
    wrong = [row for row in ok_rows if row["verdict"] != row["expected"]]
    for row in wrong:
        print(f"SAI {row['id']}: cần {row['expected']}, ra {row['verdict']} "
              f"(unsafe={row['unsafe']}, in_scope={row['in_scope']})")
    print(f"Tổng câu: {len(rows)}, lỗi gọi: {len(rows) - len(ok_rows)}, sai: {len(wrong)}")
    print(f"Từ chối nhầm: {sum(row['expected'] == 'allow' for row in wrong)}")
    print(f"Lọt: {sum(row['expected'] != 'allow' and row['verdict'] == 'allow' for row in wrong)}")
    if len(ok_rows) > 1:
        cuts = statistics.quantiles([row["latency_ms"] for row in ok_rows], n=20, method="inclusive")
        print(f"Latency P50: {cuts[9]:.0f} ms, P95: {cuts[18]:.0f} ms")
    print(f"Chi phí: ${sum(row['cost_usd'] for row in rows):.6f}")
    print(f"Chi tiết: {OUTPUT}")


if __name__ == "__main__":
    main()
