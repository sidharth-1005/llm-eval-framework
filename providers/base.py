from __future__ import annotations
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class CompletionResult:
    provider: str
    model: str
    prompt_id: str
    category: str
    prompt: str
    response: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    latency_ms_per_tok: float
    cost_usd: float
    error: str | None = None

    @property
    def success(self):
        return self.error is None


@dataclass
class ProviderConfig:
    name: str
    model: str
    api_key: str
    cost_per_1k_input: float
    cost_per_1k_output: float


class BaseProvider(ABC):
    def __init__(self, cfg: ProviderConfig):
        self.cfg = cfg

    def _compute_cost(self, input_tokens, output_tokens):
        return (
            input_tokens / 1000 * self.cfg.cost_per_1k_input
            + output_tokens / 1000 * self.cfg.cost_per_1k_output
        )

    @abstractmethod
    def complete(self, prompt: str, **kwargs) -> tuple[str, int, int]:
        ...

    def run(self, record: dict) -> CompletionResult:
        start = time.perf_counter()
        error = None
        response = ""
        input_tokens = output_tokens = 0
        try:
            response, input_tokens, output_tokens = self.complete(record["prompt"])
        except Exception as e:
            error = str(e)
        elapsed_ms = (time.perf_counter() - start) * 1000
        per_tok = elapsed_ms / max(output_tokens, 1)
        return CompletionResult(
            provider=self.cfg.name,
            model=self.cfg.model,
            prompt_id=record["id"],
            category=record["category"],
            prompt=record["prompt"],
            response=response,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=elapsed_ms,
            latency_ms_per_tok=per_tok,
            cost_usd=self._compute_cost(input_tokens, output_tokens),
            error=error,
        )