import pytest
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).parent.parent))
from providers.base import ProviderConfig, CompletionResult


def _mock_cfg(name="openai"):
    return ProviderConfig(
        name=name, model="test-model", api_key="sk-test",
        cost_per_1k_input=0.005, cost_per_1k_output=0.015,
    )

def _make_record():
    return {"id": "test_0001", "category": "factual_qa", "prompt": "What is 2+2?", "context": None, "ground_truth": "4"}


class TestBaseProvider:
    def test_cost_computation(self):
        from providers.openai_provider import OpenAIProvider
        mock_resp = MagicMock()
        mock_resp.choices[0].message.content = "4"
        mock_resp.usage.prompt_tokens = 10
        mock_resp.usage.completion_tokens = 5
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = mock_resp
        with patch("openai.OpenAI", return_value=mock_client):
            cr = OpenAIProvider(_mock_cfg()).run(_make_record())
        assert cr.success
        assert cr.cost_usd == pytest.approx(10/1000*0.005 + 5/1000*0.015, abs=1e-8)

    def test_error_captured(self):
        from providers.openai_provider import OpenAIProvider
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = RuntimeError("quota exceeded")
        with patch("openai.OpenAI", return_value=mock_client):
            cr = OpenAIProvider(_mock_cfg()).run(_make_record())
        assert not cr.success
        assert cr.error is not None

    def test_latency_recorded(self):
        from providers.groq_provider import GroqProvider
        mock_resp = MagicMock()
        mock_resp.choices[0].message.content = "Berlin"
        mock_resp.usage.prompt_tokens = 8
        mock_resp.usage.completion_tokens = 3
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = mock_resp
        with patch("groq.Groq", return_value=mock_client):
            cr = GroqProvider(_mock_cfg("groq")).run(_make_record())
        assert cr.latency_ms > 0