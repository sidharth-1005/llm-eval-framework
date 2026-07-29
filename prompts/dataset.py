from __future__ import annotations
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import PROMPTS_DIR, TASK_CATEGORIES, SAMPLE_SIZE_PER_CATEGORY

DATA_FILE = PROMPTS_DIR / "data" / "dataset.jsonl"


def load_dataset(categories=None, sample=SAMPLE_SIZE_PER_CATEGORY):
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATA_FILE}. "
            "Run: python prompts/generate_dataset.py"
        )
    cats = set(categories or TASK_CATEGORIES)
    records = {c: [] for c in cats}
    with open(DATA_FILE) as f:
        for line in f:
            r = json.loads(line)
            if r["category"] in cats:
                records[r["category"]].append(r)
    out = []
    for cat, items in records.items():
        out.extend(items[:sample] if sample else items)
    return out


def dataset_stats(records):
    from collections import Counter
    counts = Counter(r["category"] for r in records)
    return {"total": len(records), "by_category": dict(counts)}