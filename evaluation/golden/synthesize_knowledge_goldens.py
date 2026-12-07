"""Lệnh `synthesize`: sinh nháp câu kiến thức từ drafts/contexts.json bằng DeepEval Synthesizer.

Mỗi nhóm một Synthesizer với chỉ dẫn văn phong riêng (group_plan.yaml), model qua OpenRouter (`OpenRouterJudge`).
Tốn tiền LLM nên không bao giờ ghi đè kết quả cũ khi không có `--force`; sinh bù dùng `--group G --extra N`
(lấy thêm N context chưa dùng, ghi nối). File được ghi sau mỗi nhóm để dừng giữa chừng không mất phần đã xong.
"""
from __future__ import annotations

import json
import logging

from evaluation.deepeval_scorer import _judge_class
from evaluation.golden.extract_golden_key_facts import extract_key_facts
from evaluation.golden.golden_group_plan import DRAFTS_DIR, KNOWLEDGE_PATH, GroupPlan, GroupSpec
from evaluation.golden.sample_golden_contexts import read_contexts, sample_contexts, write_contexts

log = logging.getLogger(__name__)

SYNTH_TEMPERATURE = 0.7  # đa dạng câu hỏi; trích key_facts dùng 0
SYNTH_ATTEMPTS = 3  # số lần thử mỗi context khi model trả JSON hỏng


def _synthesizer(spec: GroupSpec, model):
    from deepeval.synthesizer import Synthesizer
    from deepeval.synthesizer.config import EvolutionConfig, FiltrationConfig, StylingConfig
    from deepeval.synthesizer.types import Evolution

    # Tiến hóa 1 vòng, kiểu giữ câu trả lời được từ ngữ cảnh; nhóm so sánh dùng kiểu so sánh.
    evolution = Evolution.COMPARATIVE if spec.pair else Evolution.CONCRETIZING
    return Synthesizer(
        model=model,
        async_mode=False,
        styling_config=StylingConfig(**spec.styling),
        evolution_config=EvolutionConfig(num_evolutions=1, evolutions={evolution: 1.0}),
        # critic phải chỉ định rõ, không để DeepEval tự chọn model mặc định (cần key OpenAI).
        filtration_config=FiltrationConfig(critic_model=model, max_quality_retries=1),
    )


def _draft(ctx: dict, golden) -> dict:
    return {
        "ctx_id": ctx["ctx_id"], "group": ctx["group"], "split": ctx["split"],
        "input": golden.input.strip(), "expected_output": (golden.expected_output or "").strip(),
        "context": [c["text"] for c in ctx["chunks"]],
        # Nhãn truy xuất: drug_id thật (None với DDInter bệnh/thức ăn), doc_id và mục. Dùng để tra lại chunk ở fixture-v2.
        "relevant": [{"drug_id": c["drug_id"], "doc_id": c["doc_id"], "section": c["section"]}
                     for c in ctx["chunks"]],
        "titles": [c["title"] for c in ctx["chunks"]],
        "key_facts": [], "source": "synthesizer",
    }


def _synthesize_group(spec: GroupSpec, contexts: list[dict], plan: GroupPlan) -> list[dict]:
    judge_cls = _judge_class()
    synthesizer = _synthesizer(spec, judge_cls(plan.synthesizer_model, SYNTH_TEMPERATURE))
    facts_judge = judge_cls(plan.synthesizer_model, 0)
    drafts = []
    for ctx in contexts:
        texts = [c["text"] for c in ctx["chunks"]]
        goldens = None
        for attempt in range(1, SYNTH_ATTEMPTS + 1):  # model đôi khi trả JSON hỏng: thử lại vài lần
            try:  # từng context một: một context lỗi không làm hỏng cả nhóm
                goldens = synthesizer.generate_goldens_from_contexts(
                    contexts=[texts], include_expected_output=True, max_goldens_per_context=1)
                break
            except Exception:  # noqa: BLE001
                log.warning("Synthesizer lỗi ở %s (lần %d/%d)", ctx["ctx_id"], attempt, SYNTH_ATTEMPTS,
                            exc_info=attempt == SYNTH_ATTEMPTS)
        if goldens is None:
            continue
        if not goldens or not goldens[0].input:
            log.warning("Synthesizer không sinh được câu nào cho %s", ctx["ctx_id"])
            continue
        draft = _draft(ctx, goldens[0])
        draft["key_facts"] = extract_key_facts(facts_judge, draft["input"], draft["expected_output"], texts)
        drafts.append(draft)
    print(f"  {spec.key}: {len(drafts)}/{len(contexts)} context sinh được câu")
    return drafts


def read_knowledge() -> list[dict]:
    return json.loads(KNOWLEDGE_PATH.read_text(encoding="utf-8")) if KNOWLEDGE_PATH.exists() else []


def _write_knowledge(drafts: list[dict]) -> None:
    DRAFTS_DIR.mkdir(parents=True, exist_ok=True)
    KNOWLEDGE_PATH.write_text(json.dumps(drafts, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def run_synthesize(plan: GroupPlan, force: bool, group: str | None, extra: int, split: str = "golden",
                   quota: int | None = None) -> None:
    contexts_to_add: list[dict] = []
    if extra:
        if not group:
            raise SystemExit("--extra cần --group.")
        contexts = read_contexts()
        if quota is not None and not 0 <= quota < len(plan.group(group).quotas):
            raise SystemExit(f"--quota {quota} không có trong nhóm {group} ({len(plan.group(group).quotas)} quota).")
        new = sample_contexts(plan, group=group, extra=extra, existing={c["ctx_id"] for c in contexts},
                              split=split, quota=quota)
        if not new:
            raise SystemExit(f"Nhóm {group} phía {split} không còn context chưa dùng.")
        contexts_to_add = contexts + new
        drafts, targets = read_knowledge(), new
    else:
        if KNOWLEDGE_PATH.exists() and not force:
            raise SystemExit(f"Đã có {KNOWLEDGE_PATH.name} (sinh lại tốn tiền và mất bản cũ). "
                             "Sinh bù: synthesize --group G --extra N; sinh lại toàn bộ: --force.")
        targets = read_contexts()
        if not targets:
            raise SystemExit("Chưa có drafts/contexts.json. Chạy `sample` trước.")
        if group:
            targets = [c for c in targets if c["group"] == group]
        drafts = [d for d in read_knowledge() if group and d["group"] != group] if force else []
    for spec in plan.groups:
        mine = [c for c in targets if c["group"] == spec.key]
        if mine:
            drafts += _synthesize_group(spec, mine, plan)
            _write_knowledge(drafts)
    if contexts_to_add:  # ghi sau khi sinh: lỗi giữa chừng thì context mới chưa bị coi là "đã dùng"
        write_contexts(contexts_to_add)
    print(f"Đã ghi {len(drafts)} câu nháp vào {KNOWLEDGE_PATH}")
