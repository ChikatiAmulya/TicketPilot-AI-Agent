# 🎫 TicketPilot – AI-Powered Support Ticket Triage Agent

## 📌 Project Overview

TicketPilot is an AI-powered customer support triage agent built with Python, Google's Gemini API (`google-genai`), Retrieval-Augmented Generation (RAG), and local Python tools.

It processes support tickets from `tickets.json`, classifies each ticket, assigns priority (`High`, `Medium`, `Low`), verifies order and refund details, retrieves grounded company policies via cached vector embeddings and cosine similarity, generates customer-facing replies, escalates unresolved or unsupported requests for human review, and saves every result to `processed_tickets.json`.

---

## 🏗️ Architecture

```text
tickets.json
     │
     ▼
TicketPilot Pipeline (main.py)
  ├─ 1. Priority Detection (High / Medium / Low)
  ├─ 2. Deterministic Pre-Checks
  │      ├─ classify_ticket_category()   (tools.py)
  │      ├─ lookup_order_status()        (tools.py)
  │      ├─ check_refund_eligibility()   (tools.py)
  │      └─ search_policy_docs()         (policy_retriever.py)
  │             ├─ policy_docs/*.txt
  │             ├─ embedding_cache.json
  │             └─ Cosine similarity + topic routing
  ├─ 3. Multi-Round Gemini Function-Calling Loop
  │      ├─ System instructions (agent_prompt.txt)
  │      ├─ Duplicate tool-call result caching
  │      ├─ Max tool-call safety cap (MAX_TOOL_ROUNDS = 5)
  │      ├─ 503 retry & recovery (per-ticket reset)
  │      └─ 429 daily quota exhaustion guard (blocks further API calls)
  ├─ 4. Reply Cleaning & Human-Review Escalation
  └─ 5. Save Results -> processed_tickets.json
                              │
                              ▼
                  Streamlit Dashboard (dashboard.py)
```

---

## 🚀 Key Features

1. **Support Ticket Classification**: Categorizes every ticket into `billing`, `shipping`, `bug`, or `other`.
2. **Priority Detection**: Detects `High`, `Medium`, and `Low` priority tickets based on risk and urgency keywords.
3. **Order Status Lookup**: Verifies current order status from the sample order database.
4. **Refund Eligibility Checking**: Checks individual order refund eligibility without confusing general policy text with approval.
5. **Policy-Based RAG Retrieval**: Embeds policy documents with `gemini-embedding-001`, caches vectors in `embedding_cache.json`, and retrieves relevant policies using cosine similarity.
6. **Multi-Topic Policy Search**: Retrieves multiple applicable policies for compound tickets (e.g., cancellation + refund, duplicate payment + escalation, delayed delivery + refund) while blocking undocumented topics (e.g., warranty, wrong product).
7. **Multiple Tool-Call Handling**: Supports multi-round Gemini function calling with result caching to avoid redundant executions.
8. **Tool Correction Mechanism**: Includes validation and correction tests for incorrect tool selection.
9. **Maximum Tool-Call Safety Cap**: Stops tool-calling loops at `MAX_TOOL_ROUNDS = 5` and escalates unresolved tickets.
10. **Human-Review Escalation**: Automatically flags tickets when API calls fail, required order IDs are missing, policy retrieval returns no relevant documents, refund eligibility is unverified/ineligible, or high-priority fraud/payment issues occur.
11. **Gemini 503 Retry and Recovery**: Retries transient `503` / `UNAVAILABLE` errors with exponential backoff (`MAX_API_RETRIES = 2`), blocks remaining rounds for that ticket after exhaustion, and resets the temporary flag for subsequent tickets.
12. **Gemini 429 Daily Quota Handling**: Detects daily quota exhaustion (`429 RESOURCE_EXHAUSTED` / `GenerateRequestsPerDay`), skips further generation and embedding API calls, preserves local tool findings, and flags remaining tickets for human review.
13. **Error Logging**: Logs warnings and errors via Python's `logging` module without exposing `GEMINI_API_KEY`.
14. **JSON Storage & Analytics Dashboard**: Saves all ticket results to `processed_tickets.json` for review and visualization in `dashboard.py`.

---

## 🛠️ Technologies Used

- Python (3.11+)
- Google Gemini API (`gemini-3.5-flash` & `gemini-embedding-001`)
- `google-genai` SDK
- RAG with embeddings and cosine similarity
- `python-dotenv`
- JSON-based ticket and cache storage
- Streamlit & Pandas (analytics dashboard & CSV export)
- `pytest` (automated testing)

---

## 📂 Project Structure

```text
First_AI_Agent/
├── main.py                      # Main triage pipeline, retry logic, safety cap & CLI tests
├── policy_retriever.py          # Policy chunking, embedding cache & cosine similarity RAG
├── tools.py                     # Order lookup, ticket classification & refund eligibility tools
├── agent_prompt.txt             # System prompt and policy-grounding safety rules
├── dashboard.py                 # Streamlit analytics dashboard
├── tickets.json                 # Input dataset (13 sample support tickets)
├── processed_tickets.json       # Output results saved by main.py
├── embedding_cache.json         # Cached 768-dim document embeddings
├── policy_docs/                 # Source policy knowledge base
│   ├── cancellation_policy.txt
│   ├── escalation_policy.txt
│   ├── refund_policy.txt
│   ├── return_policy.txt
│   └── shipping_policy.txt
├── test_ticketpilot_suite.py    # Comprehensive automated pytest suite (mocked APIs)
├── test_local_tools.py          # Local tool smoke test
├── test_rag_local.py            # Offline RAG loader/chunker/cache/similarity test
├── test_rag.py                  # Live RAG policy validation test
├── test_rag_retrieval.py        # Live RAG retrieval test
├── test_tool_correction.py      # Manual tool decision correction test
├── requirements.txt
├── .env                         # Local API key (ignored by git)
└── README.md
```

---

## ⚙️ Installation

1. Clone the repository:
   ```bash
   git clone <YOUR_GITHUB_REPOSITORY_URL>
   cd First_AI_Agent
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
   To run the automated `pytest` suite, also install `pytest` if not already installed:
   ```bash
   pip install pytest
   ```

---

## 🔐 Environment Setup

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_api_key_here
```

- Never commit `.env` or expose your `GEMINI_API_KEY`.
- `.env` is already excluded in `.gitignore`.

---

## ▶️ How to Run the Agent

### 1. Build or refresh the policy embedding index (optional if cache is up to date)
```bash
python policy_retriever.py
```

### 2. Process all 13 support tickets
```bash
python main.py
```
Results are saved to `processed_tickets.json`.

### 3. Launch the Streamlit dashboard
```bash
streamlit run dashboard.py
```

---

## 🧪 How to Run Tests

### Comprehensive Automated Suite (mocked APIs, safe for quota)
```bash
python -m pytest -v test_ticketpilot_suite.py
```

Covers:
- Tool execution and error handling
- Tool correction and loop caching
- RAG topic routing, multi-topic retrieval, caching, threshold filtering, and unsupported policies (including warranty & wrong product)
- Maximum tool-call safety cap
- Gemini 503 retry, recovery, and per-ticket reset
- Gemini 429 daily quota exhaustion guard (blocks generation & embedding calls)
- Human-review escalation rules and reply cleaning
- Full 13-ticket `main()` processing, exception isolation, and accurate summary counters

### Existing Built-in and Standalone Tests
```bash
# Offline / mocked tests (do not consume API quota)
python test_local_tools.py
python test_rag_local.py
python test_tool_correction.py
python main.py --test-safety-cap
python main.py --test-503

# Live RAG embedding tests (call Gemini embedding API)
python test_rag.py
python test_rag_retrieval.py
```

---

## 📄 Sample Output

Example console summary after processing all 13 tickets:

```text
Ticket 1: Refund not received
-----------------------------------
Ticket Priority: Medium

Category: billing
Priority: Medium
Status: Processed

Tools Called:
- classify_ticket_category
- lookup_order_status
- check_refund_eligibility
- search_policy_docs

Policy Sources Used:
- refund_policy.txt (Chunk 0, Similarity: 0.6819)

===================================
       PROCESSING SUMMARY
===================================
Total Tickets: 13
Successfully Processed: 1
Needs Human Review: 12

Processed ticket results saved to: processed_tickets.json
TicketPilot processing completed!
```

*(In the live test run above, Ticket 1 completed via Gemini API, Ticket 2 encountered repeated `503 UNAVAILABLE` responses, Ticket 3 recovered from the per-ticket 503 block and then triggered `429 RESOURCE_EXHAUSTED` free-tier daily quota exhaustion, and Tickets 4–13 were safely saved as `Needs Human Review` without making further API calls.)*

Example `processed_tickets.json` entry structure:

```json
{
    "category": "billing",
    "priority": "High",
    "tools_called": [
        "classify_ticket_category",
        "check_refund_eligibility",
        "search_policy_docs"
    ],
    "reply": "We apologize for the inconvenience. We could not safely complete your request automatically. Your ticket has been flagged for human review.",
    "policy_sources": [
        {
            "source": "escalation_policy.txt",
            "chunk_id": 0,
            "similarity": 0.65
        }
    ],
    "status": "Needs Human Review",
    "review_reasons": [
        "High-priority security/payment concern."
    ]
}
```

---

## ⚠️ Known Limitations

- **Order Database**: Uses a sample in-memory dictionary (`ORD101`–`ORD108`) in `tools.py`.
- **Policy Coverage**: Five policy documents are included (`cancellation`, `escalation`, `refund`, `return`, `shipping`). Warranty and wrong-product policies are intentionally not documented and escalate to human review.
- **Keyword-Based Routing**: `policy_retriever.py` pairs keyword topic filtering with cosine similarity to prevent false-positive matches on small policy corpora.
- **Gemini Free-Tier Quota**: The live API key may hit the daily free-tier request limit (`20` requests/day on some models). TicketPilot handles this gracefully by halting API calls and flagging remaining tickets for human review.
- **Note on `agent_prompt.txt`**: Currently preserves its existing rules, while `clean_customer_reply()` strips internal headings (`**Ticket Category:**`, `**Tools Called:**`, `**Customer Reply:**`, etc.) from customer-facing replies.

---

## 👩‍💻 Developed By

Amulya Chikati  
AI/ML Engineering Student  
Project: TicketPilot – AI Support Ticket Triage Agent
