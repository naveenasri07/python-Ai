import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

tutor_rule = """
You are a Python tutor for beginners.
Explain in 2 short sentences and give one simple example.
"""

response_1 = client.chat.completions.create(
    model="openai/gpt-oss-120b",
    messages=[
        {"role": "system", "content": tutor_rule},
        {"role": "user", "content": "What is a Python list?"}
    ]
)

print("Call 1: Python List")
print(response_1.choices[0].message.content)

print("-" * 40)

response_2 = client.chat.completions.create(
    model="openai/gpt-oss-120b",
    messages=[
        {"role": "system", "content": tutor_rule},
        {"role": "user", "content": "What is a Python dictionary?"}
    ]
)

print("Call 2: Python Dictionary")
print(response_2.choices[0].message.content)