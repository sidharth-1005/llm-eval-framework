import os
from dotenv import load_dotenv
load_dotenv()
from groq import Groq

client = Groq(api_key=os.environ["GROQ_API_KEY"])
resp = client.chat.completions.create(
    model="llama-3.3-70b-versatile",
    messages=[{"role": "user", "content": 'Output ONLY this JSON: {"score": 0.9, "reason": "test"}'}],
    temperature=0,
    max_tokens=50,
)
print(resp.choices[0].message.content)