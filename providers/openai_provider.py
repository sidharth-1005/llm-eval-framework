from __future__ import annotations
import os
from tenacity import retry, stop_after_attempt, wait_exponential
from .base import BaseProvider, ProviderConfig


class OpenAIProvider(BaseProvider):
    def __init__(self, cfg: ProviderConfig | None = None):
        if cfg is None:
            from config import PROVIDER_CONFIG
            pc = PROVIDER_CONFIG["openai"]
            cfg = ProviderConfig(
                name="openai",
                model=pc["model"],
                api_key=os.environ[pc["api_key_env"]],
                cost_per_1k_input=pc["cost_per_1k_input"],
                cost_per_1k_output=pc["cost_per_1k_output"],
            )
        super().__init__(cfg)
        from openai import OpenAI
        self._client = OpenAI(api_key=cfg.api_key)

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=10, max=60))
    def complete(self, prompt: str, **kwargs) -> tuple[str, int, int]:
        resp = self._client.chat.completions.create(
            model=self.cfg.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
        )
        text = resp.choices[0].message.content or ""
        usage = resp.usage
        return text, usage.prompt_tokens, usage.completion_tokens