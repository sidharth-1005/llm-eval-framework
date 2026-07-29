import os
import sys
from dotenv import load_dotenv
load_dotenv()
sys.path.insert(0, ".")
from config import LLM_JUDGE_MODEL
print("Judge model:", LLM_JUDGE_MODEL)

from evaluators.accuracy import AccuracyEvaluator
ev = AccuracyEvaluator()
ev._get_client()
print("Judge model in evaluator:", ev._judge_model)

record = {"category": "factual_qa", "prompt": "What is the capital of Germany?", "ground_truth": "Berlin", "context": None}
result = ev.evaluate(record, "The capital of Germany is Berlin.")
print("Result:", result)