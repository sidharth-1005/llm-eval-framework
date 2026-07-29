"""
run_eval.py
Main evaluation runner. Iterates over providers and prompts, collects results,
runs evaluators, and writes CSV reports.

Usage:
    python run_eval.py                      # full run
    python run_eval.py --sample 5           # 5 prompts per category (smoke test)
    python run_eval.py --providers openai   # single provider
"""

from __future__ import annotations
import argparse
import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from tqdm import tqdm

import config
from prompts.dataset import load_dataset, dataset_stats
from providers.base import CompletionResult
from evaluators.accuracy import AccuracyEvaluator
from evaluators.hallucination import HallucinationEvaluator
from evaluators.latency import LatencyEvaluator
from evaluators.cost import CostEvaluator
from evaluators.structured_output import StructuredOutputEvaluator


# ── Provider factory ───────────────────────────────────────────────────────────

def build_providers(names: list[str]) -> dict:
    providers = {}
    for name in names:
        try:
            if name == "openai":
                from providers.openai_provider import OpenAIProvider
                providers[name] = OpenAIProvider()
            elif name == "mistral":
                from providers.mistral_provider import MistralProvider
                providers[name] = MistralProvider()
            elif name == "groq":
                from providers.groq_provider import GroqProvider
                providers[name] = GroqProvider()
            else:
                print(f"[WARN] Unknown provider: {name}")
        except KeyError as e:
            print(f"[SKIP] {name}: missing env var {e}")
        except Exception as e:
            print(f"[SKIP] {name}: {e}")
    return providers


# ── Evaluator pipeline ─────────────────────────────────────────────────────────

def run_evaluators(record: dict, cr: CompletionResult) -> dict:
    metrics = {}

    if cr.success:
        acc = AccuracyEvaluator().evaluate(record, cr.response)
        hall = HallucinationEvaluator().evaluate(record, cr.response)
        so = StructuredOutputEvaluator().evaluate(record, cr.response)
        metrics.update(acc)
        metrics.update(hall)
        metrics.update(so)
    else:
        metrics.update({"accuracy": 0.0, "accuracy_method": "error",
                         "hallucination_rate": 1.0, "hallucination_method": "error",
                         "schema_compliance": 0.0, "json_valid": False})

    metrics.update(LatencyEvaluator().evaluate(cr))
    metrics.update(CostEvaluator().evaluate(cr))
    return metrics


# ── Weighted scoring ───────────────────────────────────────────────────────────

def compute_weighted_score(summary_row: dict) -> float:
    w = config.METRIC_WEIGHTS
    # Higher is better for accuracy and schema_compliance
    # Lower is better for hallucination_rate, latency_ms_per_tok, cost_per_1k
    score = (
        w["accuracy"] * summary_row.get("accuracy_mean", 0)
        + w["schema_compliance"] * summary_row.get("schema_compliance_mean", 0)
        - w["hallucination_rate"] * summary_row.get("hallucination_rate_mean", 0)
        - w["latency_ms_per_tok"] * min(summary_row.get("latency_ms_per_tok_mean", 100) / 100, 1)
        - w["cost_per_1k"] * min(summary_row.get("cost_per_1k_output_mean", 0.05) / 0.05, 1)
    )
    return round(score, 4)


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", type=int, default=None,
                        help="Prompts per category (overrides config)")
    parser.add_argument("--providers", nargs="+", default=None,
                        help="Providers to run (default: all active in config)")
    parser.add_argument("--categories", nargs="+", default=None,
                        help="Task categories to evaluate")
    args = parser.parse_args()

    provider_names = args.providers or config.ACTIVE_PROVIDERS
    sample = args.sample or config.SAMPLE_SIZE_PER_CATEGORY

    print("═" * 60)
    print("  LLM Evaluation Framework")
    print("═" * 60)

    # Load dataset
    records = load_dataset(categories=args.categories, sample=sample)
    stats = dataset_stats(records)
    print(f"\nDataset: {stats['total']} prompts")
    for cat, n in stats["by_category"].items():
        print(f"  {cat}: {n}")

    # Build providers
    providers = build_providers(provider_names)
    if not providers:
        print("\n[ERROR] No providers available. Check API keys in .env")
        sys.exit(1)
    print(f"\nProviders: {list(providers.keys())}")

    # Run evaluation
    all_rows = []
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    for pname, provider in providers.items():
        print(f"\n── {pname.upper()} ({provider.cfg.model}) ──")
        for record in tqdm(records, desc=pname, unit="prompt"):
            cr = provider.run(record)
            metrics = run_evaluators(record, cr)
            row = {
                "provider": cr.provider,
                "model": cr.model,
                "prompt_id": cr.prompt_id,
                "category": cr.category,
                "success": cr.success,
                "response_len": len(cr.response),
                "input_tokens": cr.input_tokens,
                "output_tokens": cr.output_tokens,
                "error": cr.error or "",
                **metrics,
            }
            all_rows.append(row)

    # Write raw results
    raw_path = config.REPORTS_DIR / f"results_{ts}.csv"
    if all_rows:
        with open(raw_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            writer.writeheader()
            writer.writerows(all_rows)
        print(f"\n✓ Raw results → {raw_path}")

    # Aggregate summary per provider
    import pandas as pd
    df = pd.DataFrame(all_rows)
    numeric_cols = ["accuracy", "hallucination_rate", "latency_ms", "latency_ms_per_tok",
                    "cost_usd", "cost_per_1k_output", "schema_compliance"]
    agg = df.groupby("provider")[numeric_cols].mean().reset_index()
    agg.columns = ["provider"] + [f"{c}_mean" for c in numeric_cols]

    # Add weighted score
    agg["weighted_score"] = agg.apply(compute_weighted_score, axis=1)
    agg = agg.sort_values("weighted_score", ascending=False).reset_index(drop=True)

    summary_path = config.REPORTS_DIR / f"summary_{ts}.csv"
    agg.to_csv(summary_path, index=False)
    print(f"✓ Summary → {summary_path}")

    # Print recommendation
    print("\n" + "═" * 60)
    print("  RESULTS SUMMARY")
    print("═" * 60)
    print(agg.to_string(index=False))
    print("\n🏆 Recommended provider:", agg.iloc[0]["provider"].upper())
    print("═" * 60)
    print("\nLaunch dashboard: streamlit run dashboard/app.py")


if __name__ == "__main__":
    main()
