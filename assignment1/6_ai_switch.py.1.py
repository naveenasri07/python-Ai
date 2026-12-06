import os
from dotenv import load_dotenv
from groq import Groq
import ollama

load_dotenv()

def ask_groq(question):
    client = Groq(api_key=os.getenv("GROQ_API_KEY"))

    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {"role": "user", "content": question}
        ]
    )

    return response.choices[0].message.content


def ask_local(question):
    response = ollama.chat(
        model="llama3.2:3b",
        messages=[
            {"role": "user", "content": question}
        ]
    )

    return response["message"]["content"]


print("1. Groq Cloud AI")
print("2. Local Ollama AI")

choice = input("Select AI provider (1 or 2): ")
question = input("Enter your question: ")

if choice == "1":
    print("\nGroq Response:")
    print(ask_groq(question))

elif choice == "2":
    print("\nLocal Ollama Response:")
    print(ask_local(question))

else:
    print("Invalid selection")