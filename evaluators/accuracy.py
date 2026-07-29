from __future__ import annotations
import os
import json
import re


LLM_JUDGE_PROMPT = """You are an expert evaluator. Score the RESPONSE against the REFERENCE or QUESTION on a scale of 0.0 to 1.0.
- 1.0 = fully correct, complete, and on-task
- 0.5 = partially correct or missing details
- 0.0 = incorrect or off-task

Output ONLY a JSON object like: {{"score": 0.85, "reason": "..."}}

QUESTION: {question}
REFERENCE: {reference}
RESPONSE: {response}
"""


def _exact_match(pred, gold):
    pred_n = pred.strip().lower()
    gold_n = gold.strip().lower()
    if pred_n == gold_n:
        return 1.0
    try:
        return 1.0 if abs(float(pred_n) - float(gold_n)) < 1e-6 else 0.0
    except ValueError:
        pass
    return 1.0 if gold_n in pred_n else 0.0


class AccuracyEvaluator:
    def __init__(self):
        self._openai = None

    def _get_client(self):
        if self._openai is None:
            from groq import Groq
            from config import LLM_JUDGE_MODEL
            self._openai = Groq(api_key=os.environ["GROQ_API_KEY"])
            self._judge_model = LLM_JUDGE_MODEL
        return self._openai

    def _llm_judge(self, question, reference, response):
        client = self._get_client()
        prompt = LLM_JUDGE_PROMPT.format(
            question=question,
            reference=reference or "(no reference - evaluate quality and task adherence)",
            response=response,
        )
        try:
            resp = client.chat.completions.create(
                model=self._judge_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                max_tokens=300,
            )
            raw = resp.choices[0].message.content or ""
            match = re.search(r'\{.*?\}', raw, re.DOTALL)
            if match:
                data = json.loads(match.group())
                return float(data.get("score", 0.0))
        except Exception:
            pass
        return 0.0

    def evaluate(self, record, response):
        category = record.get("category", "")
        ground_truth = record.get("ground_truth")

        if category == "factual_qa" and ground_truth:
            score = _exact_match(response, ground_truth)
            method = "exact_match"
        elif category == "structured_extraction" and ground_truth:
            try:
                pred = json.loads(response)
                gold = json.loads(ground_truth) if isinstance(ground_truth, str) else ground_truth
                matches = sum(
                    str(pred.get(k, "")).strip().lower() == str(v).strip().lower()
                    for k, v in gold.items()
                )
                score = matches / len(gold) if gold else 0.0
                method = "json_field_match"
            except Exception:
                score = self._llm_judge(record["prompt"], ground_truth, response)
                method = "llm_judge_fallback"
        else:
            score = self._llm_judge(record["prompt"], ground_truth or "", response)
            method = "llm_judge"

        return {"accuracy": round(score, 4), "accuracy_method": method}