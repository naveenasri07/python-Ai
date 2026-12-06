# Groq API + Ollama Local AI — VS Code Setup Guide

A beginner-friendly, step-by-step guide to run the four supplied Groq Python examples and a local Ollama model from Visual Studio Code on Windows.


---

## Contents

1. [What you will build](#1-what-you-will-build)
2. [Requirements](#2-requirements)
3. [Install the software](#3-install-the-software)
4. [Create a Groq API key](#4-create-a-groq-api-key)
5. [Create the VS Code project](#5-create-the-vs-code-project)
6. [Create and activate a Python virtual environment](#6-create-and-activate-a-python-virtual-environment)
7. [Install the Python packages](#7-install-the-python-packages)
8. [Configure the API key safely](#8-configure-the-api-key-safely)
9. [Add and understand the four Groq examples](#9-add-and-understand-the-four-groq-examples)
10. [Run the Groq examples](#10-run-the-groq-examples)
11. [Install and run Ollama locally](#11-install-and-run-ollama-locally)
12. [Call Ollama from Python](#12-call-ollama-from-python)
13. [Use Groq and Ollama from one program](#13-use-groq-and-ollama-from-one-program)
14. [8 GB RAM recommendations](#14-8-gb-ram-recommendations)
15. [Troubleshooting](#15-troubleshooting)
16. [Security checklist](#16-security-checklist)
17. [Useful official links](#17-useful-official-links)

---

## 1. What you will build

This project demonstrates two ways to use AI:

| Provider | Where the model runs | Internet needed? | API key? |
|---|---|---:|---:|
| Groq API | Groq's cloud infrastructure | Yes | Yes |
| Ollama | Your own laptop | No, after model download | No |

You will learn:

- A basic prompt sent to a cloud model.
- Two separate, independent API requests.
- A multi-turn chat that sends previous messages as conversation history.
- A direct HTTP request using `requests`.
- A local model running with Ollama.
- A simple Python program that lets you choose Groq or Ollama.

**Important:** Groq cloud models do not use your laptop's 8 GB RAM to load the model. Ollama models do use your laptop's RAM. A cloud model name such as `openai/gpt-oss-120b` is not a model to download into Ollama.

## 2. Requirements

This guide assumes:

- Windows 10 or Windows 11, 64-bit.
- Python 3.10 or newer (use a currently supported Python release).
- Visual Studio Code.
- An internet connection for software installation, Groq API calls and the initial Ollama model download.
- 8 GB RAM. Use a small local model and close unnecessary applications while it runs.

Check Python after installation:

```powershell
python --version
```

If Windows does not recognize `python`, install Python from [python.org](https://www.python.org/downloads/) and enable the option to add Python to PATH during installation.

## 3. Install the software

### 3.1 Install Visual Studio Code

1. Open [https://code.visualstudio.com/](https://code.visualstudio.com/).
2. Download the Windows installer.
3. Run the installer and complete setup.
4. Open Visual Studio Code.

### 3.2 Install the Python extension

1. In VS Code, open **Extensions** (the square icon on the left).
2. Search for **Python**.
3. Install the Microsoft Python extension.
4. If prompted, install the recommended Python debugger support too.

### 3.3 Install Ollama

1. Open [https://ollama.com/download](https://ollama.com/download).
2. Download the Windows version.
3. Run the installer.
4. Start Ollama from the Windows Start menu if it does not start automatically.

Check Ollama in a new VS Code terminal:

```powershell
ollama --version
```

If a version is printed, the command is available.

## 4. Create a Groq API key

1. Visit [https://console.groq.com/](https://console.groq.com/).
2. Sign in or create an account.
3. Open the API Keys page: [https://console.groq.com/keys](https://console.groq.com/keys).
4. Create a new key and copy it immediately.
5. Store it privately. Do not send it to anyone or commit it to GitHub.

Groq may change available model IDs. Before running the examples, check the current model list in the [Groq Console documentation](https://console.groq.com/docs/models). If a model ID in an example is no longer available to your account, replace it with a currently supported chat model ID.

## 5. Create the VS Code project

1. Create a folder named `day 1`.
2. Open VS Code.
3. Select **File → Open Folder**.
4. Select the `day 1` folder.
5. Select **Terminal → New Terminal**.

Create this project structure:

```text
day 1/
│
├── .env
├── .gitignore
├── requirements.txt
│
├── 1_groq_demo.py
├── 2_groq_message_response.py
├── 3_groq_chat.py
├── request_api.py
│
├── 5_local_ollama.py
└── 6_ai_switch.py
```

The first four Python files are the supplied Groq examples. The last two are additional Ollama examples created in this guide.

## 6. Create and activate a Python virtual environment

In the VS Code terminal, run these commands one at a time:

```powershell
python -m venv .venv
```

Activate it in PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell reports that script execution is disabled, you can use Command Prompt instead:

1. In VS Code, open the terminal profile dropdown.
2. Choose **Command Prompt**.
3. Run:

```cmd
.venv\Scripts\activate.bat
```

When activation succeeds, the terminal prompt normally starts with `(.venv)`.

### Select the virtual environment in VS Code

1. Press `Ctrl + Shift + P`.
2. Search for **Python: Select Interpreter**.
3. Select the interpreter inside this project's `.venv` folder.

## 7. Install the Python packages

Create `requirements.txt` with:

```text
llm
llm-groq
requests
python-dotenv
ollama
```

Install the packages:

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Why these packages?

| Package | Purpose |
|---|---|
| `llm` | Provides the `llm` command-line/Python library used in the supplied first three scripts |
| `llm-groq` | Adds Groq provider support to the `llm` library |
| `requests` | Sends HTTP requests in `request_api.py` |
| `python-dotenv` | Loads the key from the local `.env` file |
| `ollama` | Python client for the local Ollama service |

> The supplied first three scripts use the `llm` package and its Groq plugin. Installing only `groq` will not satisfy `import llm`. This README keeps the supplied scripts' original approach.

## 8. Configure the API key safely

In the project root, create a file named `.env`.

Add this line, replacing the placeholder with your own Groq API key:

```text
GROQ_API_KEY=gsk_REPLACE_WITH_YOUR_REAL_KEY
```

Do not add quotation marks unless the provider specifically tells you to. Do not add spaces around `=`.

Create `.gitignore` in the project root:

```gitignore
.env
.venv/
__pycache__/
*.pyc
```

This prevents Git from tracking the local environment file and virtual environment when you use Git.

### Make the key available to the supplied `llm` scripts

The `llm` library's Groq plugin reads the key from the environment. A `.env` file is not automatically loaded by every Python library. To make this reliable, add these two lines at the very beginning of each of the first three files, before `import llm`:

```python
from dotenv import load_dotenv
load_dotenv()
```

The first lines of each file should therefore look like:

```python
from dotenv import load_dotenv
load_dotenv()

import llm
```

For `request_api.py`, also load `.env` before reading `os.environ`:

```python
from dotenv import load_dotenv
load_dotenv()

import requests
import os
import json
```

## 9. Add and understand the four Groq examples

Copy the supplied code into the matching files. The examples below preserve the concepts and model IDs from the supplied files. If Groq no longer lists a model ID, use a currently available model ID from its model catalogue.

### 9.1 `1_groq_demo.py` — One simple prompt

```python
from dotenv import load_dotenv
load_dotenv()

import llm

model = llm.get_model("groq/openai/gpt-oss-120b")

response = model.prompt(
    "Explain artificial intelligence in simple words"
)

print(response.text())
```

What happens:

1. `load_dotenv()` reads the local `.env` file.
2. `llm.get_model(...)` selects the Groq model through the `llm-groq` plugin.
3. `model.prompt(...)` sends a prompt to the cloud model.
4. `response.text()` prints the generated answer.

### 9.2 `2_groq_message_response.py` — Two independent requests

```python
from dotenv import load_dotenv
load_dotenv()

import llm

model = llm.get_model("groq/openai/gpt-oss-120b")

tutor_rule = (
    "You are a Python tutor for beginners. "
    "Explain in 2 short sentences and give one simple example."
)

response_1 = model.prompt(
    "What is a Python list?",
    system=tutor_rule,
)

print("Call 1 (list):")
print(response_1.text())
print("-" * 40)

response_2 = model.prompt(
    "What is a Python dictionary?",
    system=tutor_rule,
)

print("Call 2 (dictionary - independent):")
print(response_2.text())
print("-" * 40)
```

What happens:

- The first API request asks about Python lists.
- The second API request asks about Python dictionaries.
- Both requests receive the tutor instruction.
- These are independent calls. The second call does not automatically receive the first call's conversation history.

### 9.3 `3_groq_chat.py` — Multi-turn conversation

```python
from dotenv import load_dotenv
load_dotenv()

import llm

model = llm.get_model("groq/openai/gpt-oss-120b")

tutor_rule = (
    "You are a Python tutor for beginners. "
    "Explain in 2 short sentences and give one simple example."
)

chat = model.conversation()

turn_1 = chat.prompt(
    "How do I loop through ['apple', 'milk', 'rice', 'maggi', "
    "'mushroom', 'chat-masala']?",
    system=tutor_rule,
)

print("Chat Turn 1:")
print(turn_1.text())

turn_2 = chat.prompt(
    "How do I print only items starting with 'm'?",
    system=tutor_rule,
)

print("Chat Turn 2 (remembers Turn 1):")
print(turn_2.text())
```

What happens:

- `model.conversation()` creates a conversation.
- The first prompt asks how to loop through a list.
- The second prompt is sent through the same conversation object.
- The conversation library includes previous turns as context for the follow-up.

### 9.4 `request_api.py` — Direct HTTP request

This example calls Groq's OpenAI-compatible chat-completions endpoint using `requests`, rather than the `llm` library.

```python
from dotenv import load_dotenv
load_dotenv()

import requests
import os
import json

url = "https://api.groq.com/openai/v1/chat/completions"

api_key = os.environ.get("GROQ_API_KEY")

if not api_key:
    raise ValueError(
        "GROQ_API_KEY was not found. Check your .env file."
    )

headers = {
    "Authorization": f"Bearer {api_key}",
    "Content-Type": "application/json"
}

payload = {
    "model": "qwen/qwen3.8-27b",
    "messages": [
        {
            "role": "system",
            "content": "You are an AI tutor."
        },
        {
            "role": "user",
            "content": "Explain Transformer in simple terms."
        }
    ]
}

response = requests.post(
    url,
    headers=headers,
    json=payload,
    timeout=120
)

print("HTTP Status Code:", response.status_code)

response.raise_for_status()

print(json.dumps(response.json(), indent=4))
```

What happens:

1. The URL identifies the Groq chat-completions endpoint.
2. The `Authorization` header sends the API key.
3. The JSON payload contains the model ID and messages.
4. `requests.post()` sends the HTTP POST request.
5. `raise_for_status()` reports HTTP errors.
6. The JSON response is printed in readable format.

**Model ID note:** `qwen/qwen3.8-27b` is the model ID written in the supplied file. Do not assume it is currently available. Verify it in Groq's model catalogue. If unavailable, replace it with an available model ID.

## 10. Run the Groq examples

Before running, confirm:

- The virtual environment is active (`(.venv)` appears in the terminal).
- The required packages are installed.
- `.env` contains a valid key.
- `load_dotenv()` is at the top of the relevant Python files.
- The selected model ID is available to your Groq account.
- Your laptop is connected to the internet.

Run each file separately:

### Run file 1

```powershell
python 1_groq_demo.py
```

Expected result: an AI explanation of artificial intelligence.

### Run file 2

```powershell
python 2_groq_message_response.py
```

Expected result: two answers, one about Python lists and one about dictionaries.

### Run file 3

```powershell
python 3_groq_chat.py
```

Expected result: two chat turns, with the second turn using the conversation context.

### Run file 4

```powershell
python request_api.py
```

Expected result: HTTP status `200` and a JSON response, if the key and model are valid and the request succeeds.

Run only one script at a time while learning. In VS Code, you can also open a Python file and select **Run Python File**.

## 11. Install and run Ollama locally

Groq is cloud-based. Ollama runs a model on your own laptop.

### 11.1 Download a small model for 8 GB RAM

Open the VS Code terminal and run:

```powershell
ollama pull llama3.2:3b
```

Wait for the download to finish. The download requires internet access.

Another small model you can try later:

```powershell
ollama pull qwen2.5:1.5b
```

Do not download several models at once. Start with one and check how your laptop performs.

### 11.2 Run the model

```powershell
ollama run llama3.2:3b
```

Try asking:

```text
Explain Python functions with one simple example.
```

To leave the interactive chat:

```text
/bye
```

### 11.3 Check installed and running models

List downloaded models:

```powershell
ollama list
```

List models currently loaded in memory:

```powershell
ollama ps
```

Ollama normally provides its local API at:

```text
http://localhost:11434
```

If Ollama is installed and its service is running, opening `http://localhost:11434` in a browser should show a short message that Ollama is running.

## 12. Call Ollama from Python

Create `5_local_ollama.py`:

```python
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
```

Run it:

```powershell
python 5_local_ollama.py
```

Requirements:

- Ollama must be installed and running.
- The `llama3.2:3b` model must have been downloaded.
- The Python `ollama` package must be installed in the active virtual environment.

No Groq API key is needed for this local example.

## 13. Use Groq and Ollama from one program

Create `6_ai_switch.py`:

```python
import os
from dotenv import load_dotenv
from groq import Groq
import ollama

load_dotenv()

def ask_groq(question):
    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError("GROQ_API_KEY is missing from .env")

    client = Groq(api_key=api_key)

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

choice = input("Select AI provider (1 or 2): ").strip()
question = input("Enter your question: ")

if choice == "1":
    print("\nGroq Response:")
    print(ask_groq(question))

elif choice == "2":
    print("\nLocal Ollama Response:")
    print(ask_local(question))

else:
    print("Invalid selection")
```

This file uses the official `groq` Python SDK, so add `groq` to `requirements.txt`:

```text
llm
llm-groq
groq
requests
python-dotenv
ollama
```

Install the added package:

```powershell
python -m pip install groq
```

Run:

```powershell
python 6_ai_switch.py
```

Choose `1` for Groq cloud or `2` for local Ollama.

## 14. 8 GB RAM recommendations

Your laptop has 8 GB RAM. Use lightweight models first.

| Local model | Approximate download size | Recommendation |
|---|---:|---|
| `llama3.2:3b` | Around 2 GB | Requested model; use with other apps closed |
| `qwen2.5:1.5b` | Around 1 GB | Good alternative |
| `qwen2.5:3b` | Around 2 GB | Try only if memory allows |
| 7B/8B models | Several GB | Not recommended as a starting point on 8 GB RAM |

These are approximate model download sizes, not total RAM usage. Actual memory use also includes the Ollama runtime, context, Windows, VS Code and other applications.

Recommended practices:

- Start with one local model.
- Close unnecessary browser tabs and applications.
- Keep the context length modest.
- Avoid loading multiple local models simultaneously.
- Check memory usage in Windows Task Manager.
- If the laptop becomes slow, stop the loaded model or use a smaller model.

To stop a model that is loaded in Ollama:

```powershell
ollama stop llama3.2:3b
```

## 15. Troubleshooting

| Error | What to try |
|---|---|
| `python is not recognized` | Install Python and enable Add Python to PATH. Restart VS Code. |
| `ModuleNotFoundError: No module named 'llm'` | Activate `.venv`, then run `python -m pip install llm llm-groq`. |
| `ModuleNotFoundError: No module named 'requests'` | Run `python -m pip install requests`. |
| `ModuleNotFoundError: No module named 'dotenv'` | Run `python -m pip install python-dotenv`. |
| `ModuleNotFoundError: No module named 'ollama'` | Run `python -m pip install ollama`. |
| `ModuleNotFoundError: No module named 'groq'` | Run `python -m pip install groq`. |
| API key missing | Check `.env`, spelling of `GROQ_API_KEY`, and `load_dotenv()`. |
| HTTP `401` | Check whether the API key is correct, active and copied without extra characters. |
| HTTP `404` or model error | Check the model ID and whether it is available to your account. |
| HTTP `429` | Check account limits and retry after the applicable rate-limit window. |
| Ollama command not found | Finish installing Ollama, then open a new terminal. |
| Ollama connection refused | Start the Ollama application/service and retry. |
| Ollama model not found | Run `ollama pull llama3.2:3b`. |
| Laptop becomes slow | Stop the model, close other applications, and use a smaller model. |

For more detail, see [Groq documentation](https://console.groq.com/docs) and [Ollama documentation](https://docs.ollama.com/).

## 16. Security checklist

Before publishing this project to GitHub:

- [ ] `.env` is listed in `.gitignore`.
- [ ] No real API key appears in any Python file.
- [ ] No real API key appears in screenshots, README examples or commit history.
- [ ] The example key in documentation is only a placeholder.
- [ ] The repository contains no `.venv` folder.
- [ ] If a key was accidentally published, revoke it and create a new one.

**Never commit your real `.env` file to GitHub.** A `.gitignore` rule helps prevent future tracking, but it does not remove a secret that was already committed. Revoke an exposed key immediately.

## 17. Useful official links

| Resource | Link |
|---|---|
| Groq Console | https://console.groq.com/ |
| Create Groq API key | https://console.groq.com/keys |
| Groq quickstart | https://console.groq.com/docs/quickstart |
| Groq model catalogue | https://console.groq.com/docs/models |
| Groq API reference | https://console.groq.com/docs/api-reference |
| Ollama download | https://ollama.com/download |
| Ollama documentation | https://docs.ollama.com/ |
| Ollama model library | https://ollama.com/library |
| Python download | https://www.python.org/downloads/ |
| VS Code download | https://code.visualstudio.com/ |

---

## Final execution checklist

Use this checklist from top to bottom:

- [ ] Install Python.
- [ ] Install VS Code and the Microsoft Python extension.
- [ ] Install Ollama.
- [ ] Create a Groq API key.
- [ ] Create and open the `AI-GROQ-OLLAMA` project folder.
- [ ] Create and activate `.venv`.
- [ ] Create `requirements.txt` and install packages.
- [ ] Create `.env` and `.gitignore`.
- [ ] Add `load_dotenv()` to the supplied Groq scripts.
- [ ] Run `1_groq_demo.py`.
- [ ] Run `2_groq_message_response.py`.
- [ ] Run `3_groq_chat.py`.
- [ ] Run `request_api.py`.
- [ ] Download `llama3.2:3b` with Ollama.
- [ ] Run `5_local_ollama.py`.
- [ ] Install `groq` and run `6_ai_switch.py`.

**You have now practised cloud AI API calls, direct HTTP requests, conversation history, local LLM execution and a basic multi-provider Python application.**