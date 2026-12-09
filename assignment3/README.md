```python
import os
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import logging
logging.getLogger("sentence_transformers").setLevel(logging.ERROR)
logging.getLogger("transformers").setLevel(logging.ERROR)
```

# Topic 3 — Retrieval-Augmented Generation (RAG)

**Demo:** Diagnose retrieval, grounding and policy gaps. **Student task:** Compare top-k settings in pairs (30 minutes).

Run in order. Both Qwen and MiniLM are required. Enable Kaggle internet if weights are not cached. GPU selects Qwen 3B; CPU selects 1.5B. This is device-based selection, not an automatic retry.

## 0. Load the LLM
Qwen generates answers using greedy decoding. Kaggle GPU is recommended for the lab.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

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
)

def ask_llm(system_prompt: str, user_prompt: str, max_new_tokens: int = 220) -> str:
    """
    Generate a short answer using greedy decoding.
    Helper to run deterministic inference (temperature=0 / greedy decoding).
    """
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    # 2. Wrap our role-based messages into the exact special-token format Qwen expects during inference.
    # - tokenize=False: keeps it as a readable string first so we can inspect it if needed.
    # - add_generation_prompt=True: appends the "<|im_start|>assistant\n" tag at the very end,
    #   signaling to the model: "The user is done talking—it's your turn to generate the reply."
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    # The chat template already supplies the model’s control tokens, 
    # so don’t add them again when tokenizing the formatted string.
    inputs = tokenizer([text], return_tensors="pt", add_special_tokens=False).to(model.device)
    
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
```

## 1. No RAG: What did the bot assume?
**Demo:** Read the answer before looking at the policy. Which claims would you trust? What evidence is missing?

```python
TICKETS = [
    "I was charged twice. Can I get the duplicate charge refunded?",
    "Two identical transactions hit my card yesterday. How do I get my money back?",
    "My account locked after entering the wrong password 5 times. How long until it unlocks?"
]

# Run the No-RAG baseline on the first ticket for your classroom pause
PRIMARY_TICKET = TICKETS[0]

baseline_system = (
    "You are a helpful customer support agent for AcmeCloud. "
    "Answer the customer's billing question clearly and concisely."
)

baseline_reply = ask_llm(baseline_system, PRIMARY_TICKET)

print("TICKET:", PRIMARY_TICKET)
print("-" * 60)
print("BOT REPLY (NO RAG):\n")
print(baseline_reply)
```

## 2. Chunk the policy: Keep the rule and its conditions together
**Demo:** Compare the complete POL-01 with the 180-character pieces. Find the payment-gateway-retry condition, 14-calendar-day reporting deadline and 5-business-day timing for approved refunds. Word or sentence chunks can separate rules from their conditions. Section chunks preserve them here.

```python
RAW_POLICY_DOC = """[POL-01] Duplicate Charges:
If a customer is billed more than once for the same invoice due to a payment gateway retry, AcmeCloud refunds 100% of the duplicate transaction. Customers must report duplicate charges within 14 calendar days of the transaction date. Approved duplicate refunds are issued strictly to the original payment method within 5 business days.

[POL-02] Standard Subscription Refunds:
Monthly and annual subscription fees are non-refundable once the billing cycle has started, except where required by local consumer law or in the case of a verified duplicate charge under POL-01.

[POL-03] Account Lockouts & Login Codes:
Accounts lock automatically after 5 failed sign-in attempts. Lockouts expire automatically after 30 minutes, or support can trigger an immediate password reset link to the verified primary email address.

[POL-04] Downgrades & Plan Changes:
Downgrading from Pro to Starter takes effect at the end of the current billing cycle. Partial-month credits are not issued for unused days after a downgrade.

[POL-05] Tax & VAT Adjustments:
If a business VAT ID was added after an invoice was paid, AcmeCloud can issue a tax credit note within 30 days of payment, applied toward future invoices rather than a cash refund."""

# 1. Naive fixed-character chunking (demonstrates boundary breakage)
CHUNK_SIZE = 180
naive_chunks = [RAW_POLICY_DOC[i:i+CHUNK_SIZE] for i in range(0, len(RAW_POLICY_DOC), CHUNK_SIZE)]
print(f"=== NAIVE FIXED CHUNKING ({CHUNK_SIZE} chars) ===")
for idx, c in enumerate(naive_chunks[:3], 1):
    print(f"Chunk {idx}: {repr(c)}\n")

# 2. Clean section-aware chunking with explicit IDs
CHUNKS = [{"id": block.split("]")[0][1:], "title": block.splitlines()[0], "text": block}
          for block in RAW_POLICY_DOC.strip().split("\n\n")]

print("=== SECTION-AWARE CHUNKS ===")
for c in CHUNKS:
    print(f"{c['id']} -> {len(c['text'])} chars | {c['title']}")

print("\n=== COMPLETE POL-01 ===")
print(CHUNKS[0]["text"])
    
# ==============================================================================
# TEACHING NOTE: WHY NOT WORD-LEVEL OR SINGLE-SENTENCE CHUNKING?
# ==============================================================================
# 1. Why NOT Individual Word Chunking?
#    - Zero context: A single word like "refunds" or "14" has no meaning on its own.
#      We lose WHO gets the refund, WHY, and UNDER WHAT CONDITIONS.
#    - Broken embeddings: Vector models embed meaning from phrases/sentences.
#      Comparing an embedding of the single word "days" against a full customer
#      ticket produces meaningless similarity scores.
#
# 2. Why NOT Generic Single-Sentence Chunking?
#    - Loss of conditions & exceptions: Policies rely on multi-sentence rules.
#      Look at [POL-01] above:
#        Sentence 1 states the rule ("AcmeCloud refunds 100% of the duplicate transaction.")
#        Sentence 2 states the deadline ("Customers must report... within 14 calendar days.")
#        Sentence 3 states the method ("...strictly to the original payment method within 5 business days.")
#    - If we split by sentence and retrieve top_k=1, the LLM gets Sentence 1 ("100% refund")
#      WITHOUT the 14-day deadline—causing the bot to promise refunds for 6-month-old charges!
#    - Pronoun & reference loss: Sentences starting with "It...", "This exception...", or
#      "Approved refunds..." lose their subject when separated from the preceding sentence.
#
# 3. Rule of Thumb for RAG Chunking:
#    - A chunk must be small enough to stay focused on ONE topic (low noise),
#      but self-contained enough to include ALL rules, conditions, and exceptions
#      needed to answer a question accurately without guessing.
# ==============================================================================
```

## 3. Compare retrieval before generating
**Demo:** Keyword overlap counts shared unique terms; it is not BM25. MiniLM ranks normalized embeddings by cosine similarity. Compare passages and ranks, not the numerical score scales. Exact matching misses paraphrases; vector similarity is not proof of relevance.

The old keyword implementation returned POL-01 for Ticket 2 with zero matches because it was first in document order. Enable the optional switch below to reproduce that bug safely.

```python
import re

STOP_WORDS = set("i was can get the a an to for of in on is are and or my me it be".split())

def tokenize(text: str) -> set[str]:
    """
    Converts raw text into a clean set of unique, meaningful keywords.
    1. Lowercases everything so "Refund" and "refund" match identically.
    2. Uses regex [a-z0-9]+ to strip punctuation (e.g., "twice." -> "twice", "POL-01" -> "pol", "01").
    3. Removes common filler words (STOP_WORDS like "the", "was", "can") so chunks don't rank high
       just because they share generic grammar words.
    4. Returns a Python `set` (unique words only)—meaning repeated words in a chunk only count once.
    """
    words = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower())
    return set(words) - STOP_WORDS

def keyword_retrieve(query: str, chunks: list[dict], top_k: int = 2) -> list[dict]:
    """
    Ranks all policy chunks by exact word overlap with the customer's query and returns the top K.
    1. Tokenizes the incoming customer ticket into a set of keywords (`q_tokens`).
    2. Loops through every policy chunk, tokenizes its text (`c_tokens`), and finds the exact
       intersection (`q_tokens.intersection(c_tokens)`)—the words that appear in BOTH.
    3. Scores each chunk by the count of unique overlapping words (`len(overlap)`).
    4. Sorts all chunks from highest score to lowest and slices the top `top_k` results
       to pass into the LLM prompt.
    """
    query_terms = tokenize(query)
    hits = []
    for chunk in chunks:

        matched = sorted(query_terms & tokenize(chunk["text"]))
        # Zero shared terms means no keyword match, not weak evidence.
        if matched:
            hits.append({**chunk, "score": len(matched), "matched_words": matched})
            
    return sorted(hits, key=lambda row: (-row["score"], row["id"]))[:top_k]

# ==============================================================================
# NOTE: THREE BUILT-IN LIMITATIONS OF SIMPLE KEYWORD OVERLAP
# (Setting up Step 3B Vector Search & BM25)
# ==============================================================================
# 1. No synonym or word-form awareness:
#    - Exact string matching means "charged" won't match "billed", and "twice"
#      won't match "more than once".
#    - Even closely related forms like "refunded" vs. "refund" fail to match
#      without stemming/lemmatization—leaving "duplicate" as the primary match.
#
# 2. All words are weighted equally:
#    - Matching a rare, high-signal domain word like "duplicate" gets the exact
#      same +1 point as matching a generic word like "days" or "issue".
#    - (Note: BM25 fixes this via Inverse Document Frequency [IDF], giving
#      rarer words much higher weight than common words.)
#
# 3. No length normalization:
#    - Longer chunks naturally contain more unique words, giving them a higher
#      statistical chance of accidental overlap with a query than short,
#      focused chunks.
# ==============================================================================
```

```python
from sentence_transformers import SentenceTransformer

embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

def build_vector_index(chunks):
    rows = tuple(dict(chunk) for chunk in chunks)
    vectors = embedder.encode(
        [row["text"] for row in rows], normalize_embeddings=True
    )
    return rows, vectors

# Optional exercise: after changing chunking, rerun this line to rebuild the index.
VECTOR_INDEX = build_vector_index(CHUNKS)

def vector_retrieve(query, index, top_k=1):
    rows, vectors = index
    query_vector = embedder.encode([query], normalize_embeddings=True)[0]
    scores = vectors @ query_vector
    order = sorted(
        range(len(rows)), key=lambda i: (-float(scores[i]), rows[i]["id"])
    )
    return [
        {**rows[i], "score": float(scores[i])}
        for i in order[:top_k]
    ]

def compare_retrieval(top_k):
    for i, question in enumerate(TICKETS, start=1):
        keyword = keyword_retrieve(question, CHUNKS, top_k)
        vector = vector_retrieve(question, VECTOR_INDEX, top_k)

        print(f"\nT{i}: {question}")
        print("  Keyword:",
              [(h["id"], h["matched_words"]) for h in keyword]
              or "No keyword match")
        print("  Vector: ",
              [(h["id"], round(h["score"], 3)) for h in vector])

compare_retrieval(top_k=1)

# Compare the passages, not the numerical scores. Keyword scores count shared terms; 
# vector scores measure similarity. 
# For Ticket 2, the old keyword code returned POL-01 with score zero 
# because it came first in the document. The revised code reports No keyword match. 
# In the saved MiniLM run, POL-01 ranked first; read the passage to verify why it helps.
```

## 4. Compare answers: Same question, different evidence
**Demo:** Keep the question, system prompt and generation settings fixed. Change only the retrieved evidence. Read the complete prompt before judging the answer. A citation is not proof of support.

```python
GROUNDED_SYSTEM_PROMPT = """You are an AcmeCloud support assistant.
Answer the customer's specific question using only the supplied policy excerpts.
Include any conditions needed to make your answer accurate.
Cite the supporting policy ID in square brackets after each policy claim.
If the excerpts do not answer the question, say:
"The supplied policy does not specify."
Do not invent procedures, timelines, or exceptions.
"""

# GROUNDED_SYSTEM_PROMPT = """You are an AcmeCloud support assistant.
# Use only the supplied policy excerpts to answer the customer's question.
# Explain relevant rules directly, including their conditions and deadlines.
# If customer details are missing, explain eligibility conditionally using 'if'; do not assume eligibility.
# If only part of the question is covered, answer that part and identify what is missing.
# If no relevant rule is supplied, explain what information is unavailable.
# Cite policy IDs in square brackets. Do not invent facts or procedures.
# Keep the answer concise."""

def build_rag_prompt(ticket, retrieved_chunks):
    context = "\n\n".join(c["text"] for c in retrieved_chunks)
    context = context or "(No policy excerpts retrieved.)"
    return f"Policy excerpts:\n{context}\n\nCustomer ticket:\n{ticket}"

question = TICKETS[0]

for label, hits in [
    ("Keyword overlap", keyword_retrieve(question, CHUNKS, top_k=1)),
    ("Vector search", vector_retrieve(question, VECTOR_INDEX, top_k=1)),
]:
    user_prompt = build_rag_prompt(question, hits)

    print(f"\n=== {label} | top_k=1 ===")
    print("Retrieved:", [h["id"] for h in hits])
    print(user_prompt)

    print("\nLLM ANSWER:")
    print(ask_llm(GROUNDED_SYSTEM_PROMPT, user_prompt, max_new_tokens=120))
```

## 5. Student lab — Change TOP_K (30 minutes)
**Student task:** Run at 1, then 2; try 3 if time permits. Compare retrieval coverage and live answers. Expected IDs are evaluation labels only, never model instructions. One partner runs the notebook; the other audits claims; swap roles halfway.

Full evidence is available with `SHOW_EVIDENCE=True`. Report one improvement, one thing that did not improve, and one claim verified or rejected against a passage. GPU recommended: each run generates six answers.

```python
TOP_K = 1  # STUDENT TASK: run at 1, then 2 (optionally 3).
SHOW_EVIDENCE = False  # STUDENT TASK: True to print complete retrieved passages.
EXPECTED = ["POL-01", "POL-01", "POL-03"]

for i, (question, expected) in enumerate(zip(TICKETS, EXPECTED), 1):
    print("\n" + "=" * 72)
    print(f"TICKET {i}: {question}")
    for label, hits in [("Keyword", keyword_retrieve(question, CHUNKS, TOP_K)),
                        ("Vector", vector_retrieve(question, VECTOR_INDEX, TOP_K))]:
        ids = [h["id"] for h in hits]
        print("-" * 72)
        print(f"{label} | Retrieved: {ids or 'No match'} | Expected policy present: {expected in ids}")
        if SHOW_EVIDENCE:
            for hit in hits:
                print(hit["text"])
        print("LLM answer:")
        print(ask_llm(GROUNDED_SYSTEM_PROMPT, build_rag_prompt(question, hits), max_new_tokens=120))
```

## 6. More context is not always better
Compare the answer with all five policies against the answer with only POL-01. One run does not establish that extra context caused an error.

```python
question = TICKETS[0]

hits = CHUNKS  # DEMO: all five policies
# hits = [POLICY_BY_ID["POL-01"]]
# hits = [POLICY_BY_ID["POL-03"]]  # DEMO: wrong evidence

prompt = build_rag_prompt(question, hits)
print(prompt)
print("\nLLM answer:", ask_llm(GROUNDED_SYSTEM_PROMPT, prompt, max_new_tokens=120))
```
