import os
import re
import json
from dotenv import load_dotenv
load_dotenv()
from groq import Groq

client = Groq(api_key=os.environ["GROQ_API_KEY"])

prompt = """You are an expert evaluator. Score the RESPONSE against the REFERENCE or QUESTION on a scale of 0.0 to 1.0.
- 1.0 = fully correct, complete, and on-task
- 0.5 = partially correct or missing details
- 0.0 = incorrect or off-task

Output ONLY a JSON object like: {"score": 0.85, "reason": "..."}

QUESTION: What is the capital of Germany?
REFERENCE: Berlin
RESPONSE: The capital of Germany is Berlin.
"""

resp = client.chat.completions.create(
    model="llama-3.3-70b-versatile",
    messages=[{"role": "user", "content": prompt}],
    temperature=0,
    max_tokens=300,
)
raw = resp.choices[0].message.content
print("RAW:", raw)
match = re.search(r'\{.*?\}', raw, re.DOTALL)
print("MATCH:", match.group() if match else "NO MATCH")
if match:
    data = json.loads(match.group())
    print("SCORE:", data.get("score"))