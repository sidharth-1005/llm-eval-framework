"""
Central configuration for the LLM Evaluation Framework.
Edit this file to control which providers run, sample sizes, and metric weights.
"""

from __future__ import annotations
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent
PROMPTS_DIR = ROOT / "prompts"
REPORTS_DIR = ROOT / "reports"
REPORTS_DIR.mkdir(exist_ok=True)

# ── Providers to evaluate ──────────────────────────────────────────────────────
ACTIVE_PROVIDERS = ["openai", "groq"]  # remove any to skip

PROVIDER_CONFIG = {
    "openai": {
        "model": "gpt-4o",
        "api_key_env": "OPENAI_API_KEY",
        "cost_per_1k_input": 0.005,   # USD
        "cost_per_1k_output": 0.015,
    },
    "mistral": {
        "model": "mistral-small-latest",
        "api_key_env": "MISTRAL_API_KEY",
        "cost_per_1k_input": 0.001,
        "cost_per_1k_output": 0.003,
    },
    "groq": {
        "model": "llama-3.3-70b-versatile",
        "api_key_env": "GROQ_API_KEY",
        "cost_per_1k_input": 0.00059,
        "cost_per_1k_output": 0.00079,
    },
}

# ── Dataset ────────────────────────────────────────────────────────────────────
TASK_CATEGORIES = [
    "summarisation",
    "factual_qa",
    "code_generation",
    "structured_extraction",
    "instruction_following",
]
PROMPTS_PER_CATEGORY = 160  # 160 × 5 = 800 total
# Set to a small number (e.g. 5) for a quick smoke test
SAMPLE_SIZE_PER_CATEGORY: int | None = None  # None = full dataset

# ── LLM Judge ─────────────────────────────────────────────────────────────────
LLM_JUDGE_MODEL = os.getenv("LLM_JUDGE_MODEL", "llama-3.3-70b-versatile")
LLM_JUDGE_CATEGORIES = {"summarisation", "instruction_following", "code_generation"}

# ── Metric weights (must sum to 1.0) ──────────────────────────────────────────
METRIC_WEIGHTS = {
    "accuracy":            0.35,
    "hallucination_rate":  0.25,  # inverted: lower is better
    "latency_ms_per_tok":  0.15,  # inverted
    "cost_per_1k":         0.10,  # inverted
    "schema_compliance":   0.15,
}

# ── Retry / rate-limit settings ────────────────────────────────────────────────
MAX_RETRIES = 3
RETRY_WAIT_SECONDS = 2
REQUEST_TIMEOUT = 60  # seconds
CONCURRENT_REQUESTS = 5  # asyncio semaphore limit
