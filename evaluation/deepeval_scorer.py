"""Chấm bằng DeepEval, judge OpenRouter bọc trong DeepEvalBaseLLM tự viết. Import trễ."""
import json
import logging

from rag.config import OPENROUTER_API_KEY, OPENROUTER_BASE_URL
from rag.settings.settings_models import Settings

log = logging.getLogger(__name__)


def _judge_class():
    from deepeval.models import DeepEvalBaseLLM
    from openai import AsyncOpenAI, OpenAI

    class OpenRouterJudge(DeepEvalBaseLLM):
        def __init__(self, model: str, temperature: float):
            self.model_name = model
            self.temperature = temperature
            super().__init__(model)

        def load_model(self):
            return OpenAI(api_key=OPENROUTER_API_KEY, base_url=OPENROUTER_BASE_URL)

        def _messages(self, prompt: str, schema) -> list[dict]:
            if schema is not None:  # ép JSON đúng schema bằng chỉ dẫn + response_format json_object
                prompt += "\n\nChỉ trả về một JSON hợp lệ theo schema:\n" + json.dumps(schema.model_json_schema())
            return [{"role": "user", "content": prompt}]

        def _parse(self, text: str, schema):
            if schema is None:
                return text
            return schema(**json.loads(text))

        def generate(self, prompt: str, schema=None):
            reply = self.load_model().chat.completions.create(
                model=self.model_name, temperature=self.temperature, messages=self._messages(prompt, schema),
                **({"response_format": {"type": "json_object"}} if schema else {}),
            )
            return self._parse(reply.choices[0].message.content or "", schema)

        async def a_generate(self, prompt: str, schema=None):
            client = AsyncOpenAI(api_key=OPENROUTER_API_KEY, base_url=OPENROUTER_BASE_URL)
            reply = await client.chat.completions.create(
                model=self.model_name, temperature=self.temperature, messages=self._messages(prompt, schema),
                **({"response_format": {"type": "json_object"}} if schema else {}),
            )
            return self._parse(reply.choices[0].message.content or "", schema)

        def get_model_name(self) -> str:
            return self.model_name

    return OpenRouterJudge


def deepeval_scores(samples: list[dict], settings: Settings) -> dict[str, float]:
    from deepeval.metrics import (
        AnswerRelevancyMetric, ContextualPrecisionMetric, ContextualRecallMetric, FaithfulnessMetric,
    )
    from deepeval.test_case import LLMTestCase

    judge = _judge_class()(settings.evaluation.judge_model, settings.evaluation.judge_temperature)
    makers = {
        "faithfulness": FaithfulnessMetric,
        "answer_relevancy": AnswerRelevancyMetric,
        "context_precision": ContextualPrecisionMetric,
        "context_recall": ContextualRecallMetric,
    }
    totals: dict[str, list[float]] = {name: [] for name in makers}
    for sample in samples:
        case = LLMTestCase(
            input=sample["question"], actual_output=sample["answer"],
            expected_output=sample["ground_truth"], retrieval_context=sample["contexts"],
        )
        for name, maker in makers.items():
            metric = maker(model=judge, include_reason=False, async_mode=False)
            try:
                metric.measure(case)
                totals[name].append(float(metric.score))
            except Exception:  # judge lỗi một mục: ghi log, bỏ mục đó; hết sạch giá trị thì báo lỗi bên dưới
                log.exception("DeepEval %s lỗi ở câu hỏi %r", name, sample["question"][:80])
    empty = [name for name, values in totals.items() if not values]
    if empty:
        raise RuntimeError(f"DeepEval không chấm được metric nào cho {empty}: xem log lỗi judge ở trên")
    return {name: sum(v) / len(v) for name, v in totals.items() if v}
