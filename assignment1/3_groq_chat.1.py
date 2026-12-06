import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

tutor_rule = """
You are a Python tutor for beginners.
Explain in 2 short sentences and give one simple example.
"""

messages = [
    {"role": "system", "content": tutor_rule}
]

def ask_ai(question):
    messages.append({
        "role": "user",
        "content": question
    })

    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=messages
    )

    answer = response.choices[0].message.content

    messages.append({
        "role": "assistant",
        "content": answer
    })

    return answer


print("Chat Turn 1:")
print(ask_ai("How do I loop through a Python list?"))

print("\nChat Turn 2:")
print(ask_ai("How do I print only items starting with m?"))