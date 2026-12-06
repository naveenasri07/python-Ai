import ollama

response = ollama.chat(
    model="llama3.2:3b",
    messages=[
        {
            "role": "system",
            "content": "You are a friendly AI tutor."
        },
        {
            "role": "user",
            "content": "Explain RAG in simple terms."
        }
    ]
)

print("LOCAL OLLAMA AI RESPONSE:")
print(response["message"]["content"])