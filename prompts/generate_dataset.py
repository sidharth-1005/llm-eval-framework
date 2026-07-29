from __future__ import annotations
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import PROMPTS_DIR, TASK_CATEGORIES, PROMPTS_PER_CATEGORY

random.seed(42)
DATA_DIR = PROMPTS_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)
OUTPUT = DATA_DIR / "dataset.jsonl"

SUMMARISATION_CONTEXTS = [
    ("climate", "Global average temperatures have risen by approximately 1.1°C above pre-industrial levels. The IPCC warns that limiting warming to 1.5°C requires halving emissions by 2030. Renewable energy capacity has tripled since 2015, yet fossil fuels still supply 80% of global energy. Extreme weather events are increasing in frequency and severity."),
    ("tech", "Large language models are neural networks trained on vast text corpora using self-supervised objectives. Scaling laws show performance improves predictably with compute, data, and parameters. Key challenges include hallucination, context length, and alignment with human values. Inference costs are falling rapidly as quantisation and distillation techniques mature."),
    ("health", "Antibiotic resistance is projected to cause 10 million deaths annually by 2050. Overuse in livestock and human medicine accelerates resistance development. New antibiotic classes have not been approved since the 1980s. Rapid diagnostics and antimicrobial stewardship programmes are the primary near-term interventions."),
    ("economy", "Central banks raised interest rates aggressively in 2022-23 to combat post-pandemic inflation. Core inflation in the Eurozone peaked at 5.7% before declining. Higher rates reduced mortgage affordability and cooled housing markets. Labour markets remained resilient, complicating the path to a soft landing."),
    ("space", "The Artemis programme aims to return humans to the Moon by 2026. Commercial launch costs have fallen 95% since 2000, driven by reusable rocket technology. Private companies now operate more than half of active satellites. Mars sample return missions face budget overruns and schedule delays."),
]

FACTUAL_QA_PAIRS = [
    ("What is the boiling point of water at sea level?", "100 degrees Celsius or 212 degrees Fahrenheit"),
    ("Who developed the theory of general relativity?", "Albert Einstein"),
    ("What programming language is PyTorch written in?", "Python and C++"),
    ("What does RAGAS stand for?", "Retrieval Augmented Generation Assessment"),
    ("What year was the transformer architecture introduced?", "2017"),
    ("How many layers does GPT-3 have?", "96"),
    ("What is the capital of Germany?", "Berlin"),
    ("What activation function does BERT use?", "GELU"),
    ("What does KL divergence measure?", "The difference between two probability distributions"),
    ("What is the default port for HTTP?", "80"),
    ("What does REST stand for?", "Representational State Transfer"),
    ("What does GPU stand for?", "Graphics Processing Unit"),
    ("What is the time complexity of binary search?", "O(log n)"),
    ("What does NLP stand for?", "Natural Language Processing"),
    ("What year was Python first released?", "1991"),
    ("What does LSTM stand for?", "Long Short-Term Memory"),
    ("What is the vanishing gradient problem?", "Gradients become exponentially small during backpropagation in deep networks"),
    ("What is a confusion matrix?", "A table showing predicted vs actual classifications across all classes"),
    ("What does CNN stand for?", "Convolutional Neural Network"),
    ("What is overfitting?", "When a model performs well on training data but poorly on unseen data"),
]

CODE_TASKS = [
    ("Write a Python function that returns the nth Fibonacci number using memoisation.", "python"),
    ("Implement a binary search function in Python.", "python"),
    ("Write a Python decorator that logs function call duration.", "python"),
    ("Implement a stack class in Python with push, pop, and peek methods.", "python"),
    ("Write a Python function to flatten a nested list of arbitrary depth.", "python"),
    ("Implement merge sort in Python.", "python"),
    ("Write a Python context manager that suppresses a given exception type.", "python"),
    ("Implement an LRU cache in Python using collections.OrderedDict.", "python"),
    ("Write a Python function to detect if a string is a palindrome.", "python"),
    ("Implement a simple tokeniser in Python that splits text on whitespace and punctuation.", "python"),
]

EXTRACTION_SCHEMAS = [
    {
        "context": "John Smith, 34, a software engineer from Berlin, contacted support on 2024-03-15 about order #ORD-9821 worth 349.99 euros. He requested a refund due to a defective product.",
        "schema": {"type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"}, "city": {"type": "string"}, "order_id": {"type": "string"}, "amount": {"type": "number"}, "reason": {"type": "string"}}, "required": ["name", "age", "city", "order_id", "amount", "reason"]},
        "ground_truth": {"name": "John Smith", "age": 34, "city": "Berlin", "order_id": "ORD-9821", "amount": 349.99, "reason": "defective product"},
    },
    {
        "context": "Meeting scheduled for 2024-04-10 at 14:30 CET. Attendees: Alice (PM), Bob (Engineer), Carol (Designer). Topic: Q2 roadmap review. Location: Room 3B, HQ Munich.",
        "schema": {"type": "object", "properties": {"date": {"type": "string"}, "time": {"type": "string"}, "attendees": {"type": "array", "items": {"type": "string"}}, "topic": {"type": "string"}, "location": {"type": "string"}}, "required": ["date", "time", "attendees", "topic", "location"]},
        "ground_truth": {"date": "2024-04-10", "time": "14:30 CET", "attendees": ["Alice", "Bob", "Carol"], "topic": "Q2 roadmap review", "location": "Room 3B, HQ Munich"},
    },
    {
        "context": "Product: UltraSync X200. Battery: 5000mAh. Weight: 182g. Display: 6.7-inch AMOLED, 120Hz. RAM: 12GB. Storage: 256GB. Price: $799.",
        "schema": {"type": "object", "properties": {"product": {"type": "string"}, "battery_mah": {"type": "integer"}, "weight_g": {"type": "integer"}, "display_inches": {"type": "number"}, "ram_gb": {"type": "integer"}, "storage_gb": {"type": "integer"}, "price_usd": {"type": "integer"}}, "required": ["product", "battery_mah", "weight_g", "display_inches", "ram_gb", "storage_gb", "price_usd"]},
        "ground_truth": {"product": "UltraSync X200", "battery_mah": 5000, "weight_g": 182, "display_inches": 6.7, "ram_gb": 12, "storage_gb": 256, "price_usd": 799},
    },
]

INSTRUCTION_TASKS = [
    ("List exactly 5 benefits of regular exercise. Format as a numbered list.", {"min_items": 5, "max_items": 5, "format": "numbered"}),
    ("Translate the following to German: 'The model achieved 94% accuracy on the test set.'", {"language": "German"}),
    ("Rewrite this sentence in passive voice: 'The engineer deployed the model to production.'", {"voice": "passive"}),
    ("Output only a valid JSON object with keys: name, role, and company. Use fictional values.", {"format": "json"}),
    ("Write a haiku about neural networks.", {"format": "haiku", "lines": 3}),
    ("Give me a step-by-step recipe for making coffee. Use numbered steps.", {"format": "numbered"}),
    ("Respond only with 'Yes' or 'No': Is Python a statically typed language?", {"answer": "No"}),
    ("List the vowels in the word 'evaluation' in alphabetical order, separated by commas.", {"answer": "a, i, o, u"}),
    ("Convert 100 degrees Celsius to Fahrenheit. Show only the number.", {"answer": "212"}),
    ("Write exactly three synonyms for the word 'fast', separated by commas.", {"count": 3}),
]


def make_summarisation(i):
    topic, ctx = SUMMARISATION_CONTEXTS[i % len(SUMMARISATION_CONTEXTS)]
    return {"id": f"sum_{i:04d}", "category": "summarisation", "prompt": f"Summarise the following text in 2-3 sentences:\n\n{ctx}", "context": ctx, "ground_truth": None, "metadata": {"topic": topic}}

def make_factual_qa(i):
    q, a = FACTUAL_QA_PAIRS[i % len(FACTUAL_QA_PAIRS)]
    return {"id": f"qa_{i:04d}", "category": "factual_qa", "prompt": q, "context": None, "ground_truth": a, "metadata": {}}

def make_code(i):
    task, lang = CODE_TASKS[i % len(CODE_TASKS)]
    return {"id": f"code_{i:04d}", "category": "code_generation", "prompt": task, "context": None, "ground_truth": None, "metadata": {"language": lang}}

def make_extraction(i):
    spec = EXTRACTION_SCHEMAS[i % len(EXTRACTION_SCHEMAS)]
    return {"id": f"ext_{i:04d}", "category": "structured_extraction", "prompt": f"Extract the information from the text below and return ONLY a valid JSON object matching this schema:\n{json.dumps(spec['schema'], indent=2)}\n\nText:\n{spec['context']}", "context": spec["context"], "ground_truth": json.dumps(spec["ground_truth"]), "schema": spec["schema"], "metadata": {}}

def make_instruction(i):
    task, constraints = INSTRUCTION_TASKS[i % len(INSTRUCTION_TASKS)]
    return {"id": f"inst_{i:04d}", "category": "instruction_following", "prompt": task, "context": None, "ground_truth": constraints.get("answer"), "metadata": constraints}

MAKERS = {"summarisation": make_summarisation, "factual_qa": make_factual_qa, "code_generation": make_code, "structured_extraction": make_extraction, "instruction_following": make_instruction}

def generate(n_per_category=PROMPTS_PER_CATEGORY):
    records = []
    for cat in TASK_CATEGORIES:
        for i in range(n_per_category):
            records.append(MAKERS[cat](i))
    random.shuffle(records)
    return records

if __name__ == "__main__":
    records = generate()
    with open(OUTPUT, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    print(f"Generated {len(records)} prompts to {OUTPUT}")