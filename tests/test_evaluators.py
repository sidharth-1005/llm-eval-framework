import json
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from evaluators.structured_output import StructuredOutputEvaluator, _extract_json
from evaluators.latency import LatencyEvaluator
from evaluators.cost import CostEvaluator
from providers.base import CompletionResult


def make_cr(**kwargs):
    defaults = dict(
        provider="openai", model="gpt-4o", prompt_id="test_001",
        category="factual_qa", prompt="test?", response="test answer",
        input_tokens=10, output_tokens=5, latency_ms=200.0,
        latency_ms_per_tok=40.0, cost_usd=0.0001, error=None,
    )
    defaults.update(kwargs)
    return CompletionResult(**defaults)


class TestStructuredOutput:
    def test_valid_json(self):
        schema = {"type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"}}, "required": ["name", "age"]}
        record = {"category": "structured_extraction", "prompt": "Extract", "schema": schema}
        result = StructuredOutputEvaluator().evaluate(record, '{"name": "Alice", "age": 30}')
        assert result["schema_compliance"] == 1.0

    def test_invalid_json(self):
        schema = {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}
        record = {"category": "structured_extraction", "prompt": "Extract", "schema": schema}
        result = StructuredOutputEvaluator().evaluate(record, "not json")
        assert result["schema_compliance"] == 0.0

    def test_partial_compliance(self):
        schema = {"type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"}, "city": {"type": "string"}}, "required": ["name", "age", "city"]}
        record = {"category": "structured_extraction", "prompt": "Extract", "schema": schema}
        result = StructuredOutputEvaluator().evaluate(record, '{"name": "Bob", "age": 25}')
        assert 0 < result["schema_compliance"] < 1.0

    def test_markdown_fence_stripped(self):
        assert _extract_json('```json\n{"key": "value"}\n```') == {"key": "value"}

    def test_non_extraction_compliant(self):
        record = {"category": "summarisation", "prompt": "Summarise this"}
        result = StructuredOutputEvaluator().evaluate(record, "Some summary.")
        assert result["schema_compliance"] == 1.0


class TestLatency:
    def test_basic(self):
        result = LatencyEvaluator().evaluate(make_cr(latency_ms=350.5, latency_ms_per_tok=70.1))
        assert result["latency_ms"] == pytest.approx(350.5, abs=0.01)


class TestCost:
    def test_cost_per_1k(self):
        result = CostEvaluator().evaluate(make_cr(output_tokens=100, cost_usd=0.001))
        assert result["cost_per_1k_output"] == pytest.approx(0.01, abs=1e-6)

    def test_zero_tokens(self):
        result = CostEvaluator().evaluate(make_cr(output_tokens=0, cost_usd=0.0))
        assert "cost_per_1k_output" in result


class TestDataset:
    def test_count(self):
        from prompts.generate_dataset import generate
        assert len(generate(n_per_category=5)) == 25

    def test_categories(self):
        from prompts.generate_dataset import generate
        from config import TASK_CATEGORIES
        cats = {r["category"] for r in generate(n_per_category=2)}
        assert cats == set(TASK_CATEGORIES)