from __future__ import annotations
import os
import json
import re


FAITHFULNESS_PROMPT = """You are a faithfulness evaluator. Given a CONTEXT and a RESPONSE, determine what fraction of factual claims in the RESPONSE are supported by the CONTEXT.

Output ONLY a JSON object: {{"faithfulness": 0.85, "reason": "..."}}
Where faithfulness is a float from 0.0 (completely unfaithful) to 1.0 (fully faithful).

CONTEXT: {context}
RESPONSE: {response}
"""

HALLUCINATION_NO_CONTEXT_PROMPT = """You are a hallucination evaluator. Given a QUESTION and a RESPONSE, rate the likelihood of hallucination.
Output ONLY a JSON object: {{"hallucination_rate": 0.1, "reason": "..."}}
hallucination_rate: 0.0 = no hallucinations, 1.0 = entirely hallucinated.

QUESTION: {question}
RESPONSE: {response}
"""


class HallucinationEvaluator:
    def __init__(self):
        self._client = None

    def _get_client(self):
        if self._client is None:
            from groq import Groq
            from config import LLM_JUDGE_MODEL
            self._client = Groq(api_key=os.environ["GROQ_API_KEY"])
            self._model = LLM_JUDGE_MODEL
        return self._client

    def _call_judge(self, prompt):
        client = self._get_client()
        try:
            resp = client.chat.completions.create(
                model=self._model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                max_tokens=150,
            )
            raw = resp.choices[0].message.content or ""
            match = re.search(r'\{.*?\}', raw, re.DOTALL)
            if match:
                return json.loads(match.group())
        except Exception:
            pass
        return None

    def evaluate(self, record, response):
        context = record.get("context")
        if context:
            prompt = FAITHFULNESS_PROMPT.format(context=context, response=response)
            result = self._call_judge(prompt)
            faithfulness = float(result.get("faithfulness", 0.5)) if result else 0.5
            hallucination_rate = round(1.0 - faithfulness, 4)
            method = "ragas_faithfulness_proxy"
        else:
            prompt = HALLUCINATION_NO_CONTEXT_PROMPT.format(
                question=record["prompt"], response=response
            )
            result = self._call_judge(prompt)
            hallucination_rate = float(result.get("hallucination_rate", 0.2)) if result else 0.2
            method = "llm_judge"

        return {"hallucination_rate": hallucination_rate, "hallucination_method": method}