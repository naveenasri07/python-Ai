# Session 4 — Tool Calling & Model Context Protocol (MCP)


> Converted from the supplied Jupyter notebook. Code cells are preserved as code blocks; notebook outputs are not included.


# Session 4 — Tool Calling & Model Context Protocol (MCP)

**Driving question:** How can an LLM access live information and external capabilities without being retrained?

We will build an AcmeCloud customer-support assistant through three experiments:
1. Direct function calling — the host registers and executes Python functions.
2. MCP without an LLM — discover and invoke capabilities through a standard protocol.
3. LLM + MCP — reuse the assistant with dynamically discovered tools.

**Learning outcomes:** Explain the model/host boundary, inspect tool requests and results, discover MCP capabilities, and distinguish validation from authorization.


```python
%pip install -q --upgrade "mcp[cli]"

import os
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import logging
logging.getLogger("sentence_transformers").setLevel(logging.ERROR)
logging.getLogger("transformers").setLevel(logging.ERROR)

import warnings
warnings.filterwarnings("ignore", message=".*do_sample.*is set to.*False.*")
```


```python
import json
import re
import sys
import torch

from pathlib import Path
from importlib.metadata import version
from contextlib import asynccontextmanager

from transformers import AutoModelForCausalLM, AutoTokenizer
from jsonschema import validate
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import Tool

# Automatically pick 3B on GPU, or 1.5B if a student's GPU queue didn't allocate
HAS_GPU = torch.cuda.is_available()
MODEL_ID = "Qwen/Qwen2.5-3B-Instruct" if HAS_GPU else "Qwen/Qwen2.5-1.5B-Instruct"

print(f"Device: {'GPU (' + torch.cuda.get_device_name(0) + ')' if HAS_GPU else 'CPU'}")
print(f"Loading {MODEL_ID}...")

# 1. Load the model's exact "dictionary" (vocabulary + rules).
# LLMs only understand numbers (token IDs), not raw text. Every model family (Qwen, Llama, Gemma)
# has its own unique vocabulary mapping, so we must load the tokenizer paired with MODEL_ID.
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float16 if HAS_GPU else torch.float32,
    device_map="auto"
).eval()


def ask_llm(messages: list, tools: list = None, max_new_tokens: int = 220, show_prompt: bool = False) -> str:
    """
    Generate a short answer using greedy decoding.
    Helper to run deterministic inference (do_sample=False).
    """
    # 1. Convert the common tool format into Qwen's tool format.
    model_tools = [
        {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description or "",
                "parameters": tool.input_schema
            }
        }
        for tool in tools
    ] if tools else None
    
    # 2. Wrap our role-based messages into the exact special-token format Qwen expects during inference.
    # - tokenize=False: keeps it as a readable string first so we can inspect it if needed.
    # - add_generation_prompt=True: appends the "<|im_start|>assistant\n" tag at the very end,
    #   signaling to the model: "The user is done talking—it's your turn to generate the reply."
    # Session 4: Qwen inserts tool schemas into the formatted prompt.
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, tools=model_tools
    )

    if show_prompt:
        heading("FORMATTED MODEL INPUT")
        print(prompt)

    # The chat template already supplies the model’s control tokens, 
    # so don’t add them again when tokenizing the formatted string.
    inputs = tokenizer([prompt], return_tensors="pt", add_special_tokens=False).to(model.device)
    
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,      # Greedy decoding for reproducible classroom demos
            pad_token_id=tokenizer.eos_token_id
        )

    # 3. Slice off the input prompt tokens so we keep ONLY the newly generated answer.
    # model.generate() returns the FULL sequence: [original prompt tokens + new reply tokens].
    # inputs.input_ids.shape[1] is the length of our input prompt, so slicing from that index onward
    # strips out our own question and system instructions.
    generated_ids = output_ids[0][inputs.input_ids.shape[1]:]

    # 4. Translate the generated token IDs back into human-readable text.
    # - skip_special_tokens=True: strips out control markers like "<|im_end|>" or "<|endoftext|>".
    # - .strip(): cleans up any leading/trailing whitespace or newlines.
    reply = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
    return reply

print("Model ready!")

def heading(text):
    """Separate demo outputs for readability."""
    print("\n" + "=" * 65 + "\n" + text + "\n" + "=" * 65)
```


## 1. Can the LLM access live transaction information?

In the previous session, RAG supplied external knowledge to the model. RAG can also retrieve current information when its data source supports it. Today we explore a different mechanism: letting the model request an external operation when it needs information.

**Predict before running:** Can the model determine the current status of refund R101 without customer records or tools?

The system prompt asks the model not to invent records. Observe whether it follows that instruction. A plausible answer is not evidence that the model accessed a transaction system.


```python
SYSTEM_PROMPT = """
You are an AcmeCloud customer support assistant.

Answer the customer's question accurately.

If tools are available, use them when necessary to obtain information.
Do not invent customer records, transaction details or refund statuses.

Request at most one tool call at a time.
After receiving a tool result, use it to answer the question directly.

If the required information is unavailable, say so.
Keep your response concise.
"""

QUESTION = "What is the current status of refund R101?"

def create_messages(question: str) -> list:
    """Create a new conversation with the common system prompt."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question}
    ]


# Ask the LLM without providing tools or customer records.
messages = create_messages(QUESTION)

heading("LLM WITHOUT TOOLS")
print(ask_llm(messages))
```


## 2. How can an LLM use external functions?

A tool definition describes an operation, its purpose and its argument schema. The model generates a request; the host parses, validates and executes it. The host then supplies the result to the model.

### 2.1 Define business functions and tool schemas

We reuse `mcp.types.Tool` as a common Python representation for both locally defined and MCP-discovered tools. This is a design convenience, not a requirement for function calling. No MCP connection is used in this experiment.

`ask_llm()` converts that representation into the model-specific tool format expected by Qwen's chat template. The schema is included in the formatted model input; the model generates tokens rather than executing Python.

The local functions and the MCP server share the same business logic. A tool schema describes a capability, while the function registry maps its name to an executable implementation.


**File created by this cell: `acme_data.py`**


```python

# Shared business logic — imported by both the notebook and the MCP server.
REFUNDS = {"R101": {"status": "approved", "amount_inr": 1200}, "R102": {"status": "pending", "amount_inr": 450}}
ACCOUNTS = {"C101": "active", "C102": "locked"}

def get_refund_status(refund_id: str) -> dict:
    """Look up the current refund status by refund ID."""
    return REFUNDS.get(refund_id, {"error": "Refund not found"})

def get_account_status(customer_id: str) -> dict:
    """Look up the current account status by customer ID."""
    return {"status": ACCOUNTS[customer_id]} if customer_id in ACCOUNTS else {"error": "Account not found"}

def unlock_account(customer_id: str) -> dict:
    """Unlock a fictional customer account."""
    if customer_id not in ACCOUNTS:
        return {"error": "Account not found"}
    ACCOUNTS[customer_id] = "active"
    return {"status": "active", "customer_id": customer_id}
```


```python
from acme_data import get_refund_status, get_account_status

def tool_schema(name, description, parameter):
    """Define a tool using the common MCP tool format."""

    return Tool(
        name=name,
        description=description,
        input_schema={
            "type": "object",
            "properties": {
                parameter: {"type": "string"}
            },
            "required": [parameter],
            "additionalProperties": False
        }
    )


DIRECT_FUNCTIONS = {
    "get_refund_status": get_refund_status,
    # "get_account_status": get_account_status
}

def validate_call(call, tools):
    """Validate the requested tool name and arguments."""

    # Find the requested tool and validate its arguments.
    for tool in tools:
        if tool.name == call["name"]:
            validate(call["arguments"], tool.input_schema)
            return

    raise ValueError(f"Unknown tool: {call['name']}")


async def direct_execute(name, args):
    """Execute a registered Python function."""
    return DIRECT_FUNCTIONS[name](**args)

DIRECT_TOOLS = [
    tool_schema(
        "get_refund_status",
        "Look up the current refund status by refund ID.",
        "refund_id"
    )
]

for tool in DIRECT_TOOLS:
    print(tool.model_dump_json(indent=2))
```


### 2.2 Parse, validate, execute and return the result

**Predict:** Will the model execute the function itself, or generate a request for the host?

The next cell combines the stages of a single tool-call round trip:

1. Generate a model response containing a tool request (or ordinary text).
2. Parse the Qwen tool-call markers and JSON arguments.
3. Validate the tool name and argument schema.
4. Execute through the selected adapter.
5. Append the assistant request and tool result to conversation history.
6. Generate the final response from the updated history.

Inspect `MODEL OUTPUT`, `PARSED TOOL CALL`, `TOOL RESULT` and `UPDATED CONVERSATION`. The formatted prompt is constructed inside `ask_llm()` and displayed when `show_prompt=True`. Inspect how the tool definitions are included in the model input and how the tool result is incorporated into the subsequent request.

The parser accepts one tool request per round trip. A repeated tool-execution loop is intentionally left for a later agentic AI session.

*[Notebook image attachment: function calling]*


```python
def parse_call(text):
    """Read one Qwen tool call; reject malformed or multiple calls."""
    matches = re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", text, re.S)
    
    if not matches:
        if "<tool_call>" in text:
            raise ValueError("Incomplete tool call")
        return None
        
    if len(matches) != 1:
        raise ValueError("This demo supports one call per turn")
    
    call = json.loads(matches[0])

    # Validate the basic structure of the model's request.
    if not isinstance(call, dict):
        raise ValueError("Expected a JSON object")
    
    if not isinstance(call.get("name"), str):
        raise ValueError("Invalid tool name")

    if not isinstance(call.get("arguments"), dict):
        raise ValueError("Invalid tool arguments")
    
    return call

def append_tool_result(messages, call, result):
    """Add the tool request and its result to the conversation."""

    # Record the assistant's original tool request.
    messages.append({
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "type": "function",
                "function": call
            }
        ]
    })

    # Supply the actual result returned by the function.
    messages.append({
        "role": "tool",
        "content": json.dumps(result)
    })

async def run_assistant(question, tools, execute, show_prompt=False):
    """Run a single tool-call round trip with visible intermediate results."""
    print("\n\nQuestion: ", question)
    messages = create_messages(question)
    
    # Step 1: the LLM selects a tool; it does not execute Python.
    raw = ask_llm(messages=messages, tools=tools, show_prompt=show_prompt)
    heading("MODEL OUTPUT")
    print(raw)

    try:
        # Step 2: Extract and validate the tool request.
        call = parse_call(raw)
        if call is None:
            print("No tool requested.")
            return

        heading("PARSED TOOL CALL")
        print(json.dumps(call, indent=2))

        # Validate before executing the function.
        validate_call(call, tools)
        
        # the host executes the tool through the selected adapter
        # Step 3: Execute the requested tool..
        result = await execute(call["name"], call["arguments"])
    except Exception as exc:
        print("CALL FAILED:", type(exc).__name__, str(exc)[:250])
        return
    print("TOOL RESULT:", json.dumps(result, ensure_ascii=False))
    
    # Add the tool request and result to history.
    append_tool_result(messages, call, result)
    heading("UPDATED CONVERSATION")
    print(json.dumps(messages, indent=2))

    heading("FINAL ANSWER")
    # Generate the final answer.
    print(ask_llm(messages, tools, show_prompt=show_prompt))

await run_assistant(QUESTION, DIRECT_TOOLS, direct_execute, show_prompt=True)
```


## 3. Why do we need MCP if function calling already works?

Direct function calling works well for a small application. However, each host must know how to discover or define tool schemas and invoke their implementations. Different applications may otherwise need separate integrations for the same systems.

MCP standardizes capability discovery and invocation between compatible clients and servers. It does not replace model function calling, and it is not a central intermediary service.

| Direct calling | MCP-based calling |
|---|---|
| Host defines tool schemas | Host discovers schemas from the server |
| Host dispatches to local Python functions | Host invokes tools through an MCP client |
| New capabilities require registry updates in this example | New server capabilities can be discovered without tool-specific dispatch code |

*[Notebook image attachment: why MCP]*

**Architecture:**

*[Notebook image attachment: mcp architecture]*

The host is this notebook and its orchestration. The client manages the protocol connection; the server exposes capabilities. MCP supports local stdio and remote Streamable HTTP transports. This notebook uses stdio, so no public endpoint is needed.


### 3.1 Define the MCP server

The server registers the existing business functions and exposes a resource and a reusable prompt. The account-status registration is initially commented out for the lab. The unlock tool is discoverable but is intended to be denied by the host policy.


**File created by this cell: `acme_server.py`**


```python

# Demo — actual MCP server in a separate Python process.
from mcp.server.mcpserver import MCPServer
from acme_data import get_refund_status, get_account_status, unlock_account

# Register the same business functions as discoverable MCP tools.
server = MCPServer("AcmeCloud")
server.tool()(get_refund_status)
server.tool()(unlock_account)
# server.tool()(get_account_status)  # STUDENT TASK: uncomment in lab

# Resources expose data through a URI.
@server.resource("acme://support/contact")
def support_contact() -> str:
    """Fictional support directory, not a refund submission policy."""
    return "AcmeCloud general support: support@example.invalid"

# Prompts expose reusable templates.
@server.prompt()
def support_reply(question: str) -> str:
    """Template for drafting a support reply."""
    return f"Write a concise support reply to: {question}. Do not invent facts."

if __name__ == "__main__":
    server.run(transport="stdio")
```


## 4. Can we discover and execute tools without an LLM?

Initialization negotiates protocol version and capabilities. The client discovers tool schemas using `tools/list` and invokes a tool using `tools/call`.

**Predict:** Does an MCP client need an LLM to invoke a tool?


### 4.1 Define the client connection and server lifecycle

`connect()` starts a separate server process when entered, initializes the session and closes it on exit. Server logs are written separately because stdout carries protocol messages. Defining this helper does not start the server yet.


```python
from importlib.metadata import version
import traceback

@asynccontextmanager
async def connect():
    """Start a local MCP server and initialize a client session."""
    server_path = Path("acme_server.py").resolve()
    params = StdioServerParameters(command=sys.executable, args=[str(server_path)])

    # Kaggle/Jupyter stderr may not expose a real file descriptor.
    # Give the subprocess a real file for logs; stdout is reserved for MCP messages.
    log_path = Path("acme_server.log").resolve()
    try:
        with log_path.open("w", encoding="utf-8") as log:
            # 1. Start the server process and open its protocol streams.
            async with stdio_client(params, errlog=log) as (read, write):
                # 2. Create the client and negotiate protocol capabilities.
                async with ClientSession(read, write, read_timeout_seconds=30.0) as session:
                    await session.initialize()
                    # 3. Keep the connection open until the caller finishes.
                    yield session
    except Exception as exc:
        print(f"MCP SDK: {version('mcp')} | Python: {sys.version.split()[0]}")
        print("Server log:", log_path.read_text(errors="replace") if log_path.exists() else "Unavailable")
        # Print nested exceptions instead of only the outer TaskGroup error.
        traceback.print_exception(type(exc), exc, exc.__traceback__, file=sys.stdout)
        raise
```


### 4.2 Discover tools and invoke one directly

Inspect the discovered names, descriptions and argument schemas. Then invoke the refund-status tool with an explicit argument. No model inference is involved.

Compare the result with the local function result in Section 2. The business operation is the same; the invocation mechanism is different.


```python
async with connect() as session:
    # Discover tools and their argument schemas from the server.
    discovered = await session.list_tools()
    heading("DISCOVERED TOOLS")

    for tool in discovered.tools:
        print("\nTool:", tool.name)
        print("Description:", tool.description)
        print("Schema:")
        print(json.dumps(tool.input_schema, indent=2))


    # Invoke a tool directly without involving the LLM.
    heading("DIRECT MCP TOOL CALL")

    result = await session.call_tool("get_refund_status", {"refund_id": "R101"})

    print(json.dumps(
        result.model_dump(mode="json", exclude_none=True),
        indent=2
    ))
```


## 5. Can the LLM use dynamically discovered MCP tools?

We reuse `ask_llm()`, `validate_call()` and `run_assistant()` from Section 2without modifying their implementation. The host obtains tool schemas dynamically through MCP discovery and supplies an MCP execution adapter instead of the local Python dispatcher.

The host converts discovered schemas into Qwen's tool format. The model does not connect to the server itself.

**Authorization:** The adapter allows known read-only tools and denies other operations. Tool descriptions and results are untrusted data; they cannot grant permission.

*[Notebook image attachment: direct vs mcp]*


```python
# Host permission policy.
# Discovering a tool does not automatically authorize its execution.
READ_ONLY = {
    "get_refund_status",
    "get_account_status"
}
   
async def run_mcp(question):
    """Discover MCP tools and run the same assistant loop as Section 2."""
    async with connect() as session:

        # Discover tools and schemas from the MCP server.
        discovered = await session.list_tools()

        heading("DISCOVERED MCP TOOLS")
        for tool in discovered.tools:
            print(tool.name)

        async def execute(name, args):
            # Check permissions before sending any request to the server.
            if name not in READ_ONLY:
                return {"error": "Denied by host: operation is not authorized"}
                
            # MCP replaces the direct Python function dispatch.
            # Send the tool request through the MCP protocol.
            result = await session.call_tool(name, args)
            return {
                "is_error": result.is_error,
                "content": [item.model_dump(mode="json") for item in result.content]
                }

        await run_assistant(question, discovered.tools, execute)

await run_mcp(QUESTION)
```


## 6. What else can an MCP server provide?

| Capability | Purpose | Example |
|---|---|---|
| Tools | Callable operations | Refund-status lookup |
| Resources | Data identified by a URI | Support contact directory |
| Prompts | Reusable prompt templates | Support reply template |

The host chooses whether to read resources or retrieve prompts. They are not automatically injected into the LLM. This demonstration accesses them directly through the client.


```python
async with connect() as session:

    # Discover and read resources.
    heading("MCP RESOURCES")

    resources = await session.list_resources()

    for resource in resources.resources:
        print(resource.uri)

    resource = await session.read_resource(
        "acme://support/contact"
    )

    print("\nRESOURCE CONTENT:")
    print(resource.contents[0].text)

    # Discover and retrieve reusable prompt templates.
    heading("MCP PROMPTS")

    prompts = await session.list_prompts()

    for prompt in prompts.prompts:
        print(prompt.name)

    prompt = await session.get_prompt(
        "support_reply",
        {"question": QUESTION}
    )

    print("\nPROMPT CONTENT:")
    print(prompt.messages[0].content.text)
```


## 7. Does discovering a tool authorize its execution?

Schema validation checks whether a request has the expected name and arguments. Authorization checks whether the operation is permitted. A valid request can still be denied.

**Predict:** If the model requests `unlock_account` with a valid customer ID, should the host execute it?

If the model generates a valid `unlock_account` request, the host's authorization policy denies execution before invoking the tool on the MCP server. If the model never requests the tool, that is not evidence that authorization worked.

An unknown refund ID should return an error from the underlying function. Observe whether the model correctly communicates this error rather than inventing a refund status. The optional second call tests this behaviour.

Production systems also require server-side identity and authorization, least privilege, approval for sensitive actions and audit logs. This local demo is not a production security boundary.


```python
# DEMO: the model may request the operation, but the host must deny execution.
await run_mcp("Unlock customer C102's account.")
await run_mcp("What is the status of refund R999?")
```


## 8. Student lab — Can we extend the assistant without changing its orchestration?

**30 minutes.** xtend the assistant with a new capability without modifying its orchestration or execution adapter.

1. Run the account-status question below before registering the tool. Record the discovered tools and model response.
2. Uncomment the account-status registration in Section 3 and rerun the server-writing cell.
3. Repeat the question. Each call starts a fresh server, so discovery reflects the new registration. Do not modify the host or execution adapter; the existing allowlist already permits this tool.
4. Try another customer ID and an unknown ID. Compare the requested arguments, tool results and final answers.
5. Try the unauthorized unlock from Section 7 and distinguish a host denial from a model-selection failure.

**Optional extension:** Define and register a new read-only capability. Observe discovery, then explicitly authorize it in the host policy before testing execution. No tool-specific dispatch code should be needed.

**Report:** One successful call, one failure or denial, and an explanation of why discovery does not imply authorization. If the model does not request the correct tool, record a model-selection failure rather than an MCP failure.

Restore the commented registration after the exercise.


```python
LAB_QUESTION = "What is the current account status of customer C102?"  # STUDENT TASK: change ID or question
await run_mcp(LAB_QUESTION)
```


## Recap — Function calling versus MCP

Function calling is how a model requests an operation. MCP standardizes discovery and invocation between clients and servers. Neither guarantees correct model decisions or authorization.

**Check your understanding:** Does the model execute Python? Can MCP work without an LLM? Does adding a server tool require model retraining? Does discovery grant permission?

**Next step:** This notebook deliberately supports a single tool-call round trip. A more capable agent can repeat model inference and tool execution until a task is complete, subject to explicit stopping conditions and execution limits.
