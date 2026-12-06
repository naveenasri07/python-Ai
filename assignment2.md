# Day 2 Assignment: Test Your Support-Ticket Classifier

## 1. Introduction

This assignment focuses on testing an AI-powered support-ticket classification system using a Large Language Model (LLM).

In modern companies, customers contact support teams to report problems, ask questions, request refunds, and suggest new features. Handling every support request manually can take time. An AI-based support-ticket classifier can help by understanding customer messages and assigning them to the appropriate support category.

Examples:
- Duplicate payment or refund issue → **Billing**
- Application crash or feature failure → **Technical Issue**
- Login or password problem → **Account Access**
- Request for a new feature → **Feature Request**

## 2. Objectives

The objectives are to:
1. Create five fictional support tickets and assign the correct categories manually.
2. Compare zero-shot and few-shot prompting using the same five tickets.
3. Apply a JSON output template and evaluate the validity of the model responses.
4. Calculate both routing scores, the JSON validity score, and identify one limitation.

## 3. Classification categories

| Category | Description |
|---|---|
| `Billing` | Payment, invoice, refund, or subscription-charge issues |
| `Technical Issue` | Problems using a feature or service, including errors and failures |
| `Account Access` | Login, password, verification, or account-lockout problems |
| `Feature Request` | Requests for a new feature or an enhancement |

## 4. Task 1 – Create five fictional support tickets

A support ticket is a message submitted by a customer when they experience a problem or need assistance with a product or service. The expected labels below are assigned **before** running the model. They act as the ground truth for evaluating predictions.

| Ticket ID | Fictional customer support ticket | Expected category |
|---|---|---|
| TKT-001 | I was charged twice for my monthly subscription. Please check the duplicate payment and refund the extra amount. | `Billing` |
| TKT-002 | The dashboard keeps showing a blank screen whenever I click the Reports tab. I have refreshed the page, but the issue continues. | `Technical Issue` |
| TKT-003 | I forgot my password and the password-reset email is not arriving. I cannot sign in to my account. | `Account Access` |
| TKT-004 | It would be helpful if the application had a dark mode so that users could work comfortably at night. | `Feature Request` |
| TKT-005 | The mobile application closes unexpectedly whenever I upload a PDF file. Please fix this crash. | `Technical Issue` |

### Explanation of labels

- **TKT-001 – Billing:** The customer reports a duplicate subscription charge and requests a refund.
- **TKT-002 – Technical Issue:** The Reports tab is not displaying correctly.
- **TKT-003 – Account Access:** The customer cannot sign in because password recovery is not working.
- **TKT-004 – Feature Request:** The customer suggests a new dark mode option.
- **TKT-005 – Technical Issue:** The mobile application crashes during a PDF upload.

Pre-labelling establishes the correct answer for each ticket. Comparing model predictions with these expected labels allows us to identify correct and incorrect classifications and calculate routing accuracy.

## 5. Task 2 – Compare zero-shot and few-shot prompting

The same five tickets are classified using two prompting techniques. To make the comparison fair, keep the model, generation settings, ticket text, ticket order, and category definitions unchanged. Only the prompting approach should change.

### 5.1 Zero-shot prompting

**Definition:** Zero-shot prompting asks the model to perform a task using instructions alone, without providing labelled examples.

#### Zero-shot prompt

```text
You are a customer-support ticket classifier.

Classify each support ticket into exactly one of these categories:
- Billing
- Technical Issue
- Account Access
- Feature Request

Choose the category that best represents the customer's main problem.
Do not create new categories. Return the ticket ID and predicted category
for every ticket. Do not provide explanations.

Tickets:
TKT-001: I was charged twice for my monthly subscription. Please check
the duplicate payment and refund the extra amount.

TKT-002: The dashboard keeps showing a blank screen whenever I click the
Reports tab. I have refreshed the page, but the issue continues.

TKT-003: I forgot my password and the password-reset email is not arriving.
I cannot sign in to my account.

TKT-004: It would be helpful if the application had a dark mode so that
users could work comfortably at night.

TKT-005: The mobile application closes unexpectedly whenever I upload
a PDF file. Please fix this crash.
```

#### Illustrative zero-shot predictions

| Ticket ID | Expected category | Example prediction | Result |
|---|---|---|---|
| TKT-001 | Billing | Billing | Correct |
| TKT-002 | Technical Issue | Technical Issue | Correct |
| TKT-003 | Account Access | Account Access | Correct |
| TKT-004 | Feature Request | Technical Issue | Incorrect |
| TKT-005 | Technical Issue | Technical Issue | Correct |

**Illustrative zero-shot routing score: 4/5 (80%).**

This example shows a possible error for TKT-004: the model may focus on the application context instead of recognising that the customer is requesting a new feature.

### 5.2 Few-shot prompting

**Definition:** Few-shot prompting provides a small number of labelled examples before asking the model to perform a task. These examples help the model understand the intended categories and output pattern.

#### Few-shot prompt

```text
You are a customer-support ticket classifier.

Classify each support ticket into exactly one of these categories:
- Billing
- Technical Issue
- Account Access
- Feature Request

Use the examples below to understand the categories.

Examples:
1. Ticket: "My card was charged twice for the same order. Please refund
   the duplicate payment."
   Category: Billing

2. Ticket: "The application displays an error when I open the dashboard."
   Category: Technical Issue

3. Ticket: "I cannot log in because I forgot my password and the reset
   link is not working."
   Category: Account Access

4. Ticket: "Please add a dark mode option to the application."
   Category: Feature Request

Now classify the following tickets. Choose exactly one category for each.
Do not create new categories. Return the ticket ID and predicted category
for every ticket. Do not provide explanations.

Tickets:
TKT-001: I was charged twice for my monthly subscription. Please check
the duplicate payment and refund the extra amount.

TKT-002: The dashboard keeps showing a blank screen whenever I click the
Reports tab. I have refreshed the page, but the issue continues.

TKT-003: I forgot my password and the password-reset email is not arriving.
I cannot sign in to my account.

TKT-004: It would be helpful if the application had a dark mode so that
users could work comfortably at night.

TKT-005: The mobile application closes unexpectedly whenever I upload
a PDF file. Please fix this crash.
```

#### Illustrative few-shot predictions

| Ticket ID | Expected category | Example prediction | Result |
|---|---|---|---|
| TKT-001 | Billing | Billing | Correct |
| TKT-002 | Technical Issue | Technical Issue | Correct |
| TKT-003 | Account Access | Account Access | Correct |
| TKT-004 | Feature Request | Feature Request | Correct |
| TKT-005 | Technical Issue | Technical Issue | Correct |

**Illustrative few-shot routing score: 5/5 (100%).**

The labelled examples make the distinction between a technical problem and a feature request clearer in this illustrative evaluation.

### 5.3 Comparison

| Feature | Zero-shot prompting | Few-shot prompting |
|---|---|---|
| Labelled examples | Not provided | Provided |
| Instructions | Provided | Provided |
| Prompt length | Usually shorter | Usually longer |
| Preparation | Simple | Requires examples |
| Context provided | Less | More |
| Illustrative correct predictions | 4 out of 5 | 5 out of 5 |
| Illustrative routing score | 80% | 100% |

### 5.4 Fixed experiment settings

Use the same settings for both prompts:
- **Model:** Use the same model and version for every run.
- **Temperature:** `0` or the lowest available value.
- **Top-p:** `1`, if configurable.
- **Maximum output tokens:** `300` or higher.
- **Ticket input:** Exactly the same five tickets in the same order.

Record the actual model name/version and settings used. Do not change model settings between runs.

### 5.5 Routing score calculation

Routing accuracy measures the percentage of tickets classified into the correct categories.

\[
\text{Routing Accuracy} =
\frac{\text{Number of Correct Predictions}}
{\text{Total Number of Tickets}} \times 100
\]

**Zero-shot example:**

\[
\frac{4}{5}\times100=80\%
\]

**Few-shot example:**

\[
\frac{5}{5}\times100=100\%
\]

These are illustrative scores. Calculate the actual scores from the outputs generated by your model.

## 6. Task 3 – Apply a JSON output template

### What is JSON?

JSON stands for **JavaScript Object Notation**. It is a lightweight data format used to store and exchange structured information between applications.

Instead of returning ordinary sentences, the model is instructed to return information in a predefined structure. This makes its output easier for software applications to validate, store, and process.

### Why is JSON useful?

A company may receive thousands of support tickets. Structured JSON allows another application to read fields such as ticket ID, category, priority, and summary without having to interpret a paragraph of text.

### JSON prompt addition

Use the few-shot prompt and add these output requirements:

```text
Return only valid JSON. Do not include Markdown code fences,
comments, or text before or after the JSON.

Use exactly this structure:

{
  "tickets": [
    {
      "ticket_id": "TKT-001",
      "category": "Billing",
      "priority": "High",
      "summary": "Duplicate subscription payment reported."
    }
  ]
}

Rules:
- The top-level value must be an object containing a "tickets" array.
- Include exactly five ticket objects, one for each supplied ticket.
- Each object must contain ticket_id, category, priority, and summary.
- category must be one of: Billing, Technical Issue, Account Access,
  Feature Request.
- priority must be one of: Low, Medium, High.
- Keep summaries short and faithful to the ticket.
- Use double quotes for all JSON keys and string values.
- Do not add trailing commas.
```

### Example JSON response for all five tickets

```json
{
  "tickets": [
    {
      "ticket_id": "TKT-001",
      "category": "Billing",
      "priority": "High",
      "summary": "Customer reports a duplicate subscription charge and requests a refund."
    },
    {
      "ticket_id": "TKT-002",
      "category": "Technical Issue",
      "priority": "Medium",
      "summary": "Reports tab displays a blank screen when opened."
    },
    {
      "ticket_id": "TKT-003",
      "category": "Account Access",
      "priority": "High",
      "summary": "Customer cannot sign in because the password-reset email is not arriving."
    },
    {
      "ticket_id": "TKT-004",
      "category": "Feature Request",
      "priority": "Low",
      "summary": "Customer requests a dark mode option."
    },
    {
      "ticket_id": "TKT-005",
      "category": "Technical Issue",
      "priority": "High",
      "summary": "Mobile application crashes when the customer uploads a PDF file."
    }
  ]
}
```

### Explanation of JSON fields

| Field | Purpose |
|---|---|
| `ticket_id` | Unique identification of the support ticket |
| `category` | Classification assigned by the model |
| `priority` | Urgency level assigned to the ticket |
| `summary` | Short description of the customer's issue |

### JSON validation criteria

A response is counted as valid only when:
1. It can be parsed by a standard JSON parser.
2. The top-level value is an object containing a `tickets` array.
3. The array contains exactly five ticket objects.
4. Every object contains all four required fields.
5. Every category belongs to the allowed category list.
6. Every priority belongs to the allowed priority list.
7. The five ticket IDs match the supplied tickets, without missing or duplicate IDs.

### Python example for checking JSON syntax

Python's built-in `json` module can check whether a response is valid JSON syntax.

```python
import json

response = 