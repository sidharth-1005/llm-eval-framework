# LLM Evaluation Framework

A unified evaluation harness for benchmarking LLM providers across multiple quality dimensions on a standardised prompt dataset.

## Overview

Benchmarks **OpenAI GPT-4o**, **Mistral 7B**, and **LLaMA 3.3 70B** (via Groq) across:
- 800 prompts across 5 task categories
- 5 quality metrics per model
- Automated Streamlit dashboard + CSV export

## Task Categories

| Category | Count | Evaluation Method |
|---|---|---|
| Summarisation | 160 | LLM judge |
| Factual QA | 160 | Exact match + LLM judge |
| Code Generation | 160 | Execution + LLM judge |
| Structured Extraction | 160 | JSON schema validation |
| Instruction Following | 160 | LLM judge |

## Metrics

- **Accuracy** — exact match and LLM-as-judge score (0–1)
- **Hallucination Rate** — RAGAS faithfulness metric
- **Latency** — average ms per output token
- **Cost** — USD per 1000 tokens
- **Structured Output Compliance** — JSON schema pass rate

## Project Structure

```
llm-eval-framework/
├── prompts/                  # Prompt dataset + ground truth
│   ├── dataset.py            # Dataset loader
│   └── generate_dataset.py   # Dataset generation script
├── evaluators/               # Metric evaluators
│   ├── accuracy.py
│   ├── hallucination.py
│   ├── latency.py
│   ├── cost.py
│   └── structured_output.py
├── providers/                # LLM provider wrappers
│   ├── base.py
│   ├── openai_provider.py
│   ├── mistral_provider.py
│   └── groq_provider.py
├── dashboard/                # Streamlit dashboard
│   └── app.py
├── reports/                  # Auto-generated outputs
├── tests/                    # Unit tests
│   ├── test_evaluators.py
│   └── test_providers.py
├── run_eval.py               # Main evaluation runner
├── config.py                 # Configuration
├── requirements.txt
├── .env.example
└── README.md
```

## Setup

```bash
# Clone and install
git clone <your-repo-url>
cd llm-eval-framework
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt

# Set up API keys
cp .env.example .env
# Fill in your keys in .env

# Generate prompt dataset (one-time)
python prompts/generate_dataset.py

# Run full evaluation
python run_eval.py

# Launch dashboard
streamlit run dashboard/app.py
```

## Configuration

Edit `config.py` to:
- Select which providers to benchmark
- Adjust prompt sample size (default: full 800)
- Set metric weights for final scoring
- Toggle LLM judge model

## Output

- `reports/results_<timestamp>.csv` — raw per-prompt results
- `reports/summary_<timestamp>.csv` — aggregate scores per model
- Streamlit dashboard at `localhost:8501`

## API Keys Required

| Provider | Key |
|---|---|
| OpenAI | `OPENAI_API_KEY` |
| Mistral | `MISTRAL_API_KEY` |
| Groq | `GROQ_API_KEY` |
| LLM Judge (OpenAI) | same as OPENAI_API_KEY |
