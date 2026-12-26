import os
import json
import logging
import sys
import re
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from dotenv import load_dotenv
from google import genai
from google.genai import types

from policy_retriever import search_policy_docs
from tools import (
    lookup_order_status,
    classify_ticket_category,
    check_refund_eligibility,
)

# ============================================================
# TICKETPILOT - FINAL INTEGRATED MAIN
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL = "gemini-3.5-flash"
MAX_TOOL_ROUNDS = 5
MAX_API_RETRIES = 2

RAG_SIMILARITY_THRESHOLD = 0.62
RAG_TOP_K = 3

DAILY_QUOTA_EXHAUSTED = False
GEMINI_TEMPORARILY_UNAVAILABLE = False

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s",
)

load_dotenv(BASE_DIR / ".env")
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError(
        "GEMINI_API_KEY was not found. Check your .env file."
    )

client = genai.Client(api_key=api_key)

PROMPT_FILE = BASE_DIR / "agent_prompt.txt"
if not PROMPT_FILE.exists():
    raise FileNotFoundError("agent_prompt.txt was not found.")

system_prompt = PROMPT_FILE.read_text(encoding="utf-8")


# ============================================================
# 1. PRIORITY AND INTENT DETECTION
# ============================================================

def get_ticket_text(ticket):
    return (
        str(ticket.get("subject", "")) + " " +
        str(ticket.get("body", ""))
    ).strip()


def detect_ticket_priority(ticket):
    text = get_ticket_text(ticket).lower()

    high_priority_keywords = [
        "duplicate payment",
        "fraud",
        "unauthorized payment",
        "account hacked",
        "account blocked",
        "security breach",
        "urgent",
        "stolen account",
        "suspicious transaction",
    ]

    medium_priority_keywords = [
        "refund",
        "payment deducted",
        "delivery delayed",
        "order not received",
        "login error",
        "technical issue",
        "damaged product",
        "cancel order",
    ]

    if any(word in text for word in high_priority_keywords):
        return "High"

    if any(word in text for word in medium_priority_keywords):
        return "Medium"

    return "Low"


def is_refund_request(text):
    text = text.lower()
    return any(term in text for term in (
        "refund", "money back", "charged twice",
        "charged more than once", "payment reversed",
    ))


def needs_order_lookup(text):
    text = text.lower()
    terms = (
        "where is my order", "order status", "track my order",
        "tracking", "delivery", "delivered", "shipped",
        "shipping", "package", "parcel", "order not received",
        "has not arrived", "not arrived", "delayed",
        "cancel", "cancellation", "order not placed",
        "order confirmation",
    )
    return any(term in text for term in terms)


def needs_policy_lookup(text):
    text = text.lower()
    terms = (
        "refund", "money back", "charged twice",
        "charged more than once", "return", "damaged",
        "defective", "shipping", "delivery", "tracking",
        "cancel", "cancellation", "policy", "company rule",
        "fraud", "unauthorized payment", "human support",
        "escalation", "escalate", "manager", "supervisor",
        "senior support", "human review", "warranty",
        "wrong product", "incorrect product", "wrong item",
        "incorrect item", "different product", "different item",
    )
    return any(term in text for term in terms)


# ============================================================
# 2. TOOL REGISTRATION
# ============================================================

def search_policy_for_agent(query, top_k=RAG_TOP_K):
    if DAILY_QUOTA_EXHAUSTED:
        return {"error": "Gemini daily quota exhausted."}

    return search_policy_docs(
        query=query,
        top_k=top_k,
        min_similarity=RAG_SIMILARITY_THRESHOLD,
    )


tool_functions = {
    "lookup_order_status": lookup_order_status,
    "classify_ticket_category": classify_ticket_category,
    "check_refund_eligibility": check_refund_eligibility,
    "search_policy_docs": search_policy_for_agent,
}

order_tool = types.FunctionDeclaration(
    name="lookup_order_status",
    description="Check the current status of a customer's order.",
    parameters_json_schema={
        "type": "object",
        "properties": {
            "order_id": {"type": "string"},
        },
        "required": ["order_id"],
    },
)

classify_tool = types.FunctionDeclaration(
    name="classify_ticket_category",
    description=(
        "Classify a support ticket into billing, shipping, bug, or other. "
        "Use this for every ticket."
    ),
    parameters_json_schema={
        "type": "object",
        "properties": {
            "text": {"type": "string"},
        },
        "required": ["text"],
    },
)

refund_tool = types.FunctionDeclaration(
    name="check_refund_eligibility",
    description=(
        "Check the sample order database for individual refund eligibility. "
        "This does not replace company refund policy."
    ),
    parameters_json_schema={
        "type": "object",
        "properties": {
            "order_id": {"type": "string"},
        },
        "required": ["order_id"],
    },
)

policy_tool = types.FunctionDeclaration(
    name="search_policy_docs",
    description=(
        "Search company policy documents. Use before answering about refunds, "
        "shipping, delivery, returns, cancellation, or escalation. "
        "Never invent a policy if no relevant text is returned."
    ),
    parameters_json_schema={
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "top_k": {"type": "integer"},
        },
        "required": ["query"],
    },
)

agent_tool = types.Tool(
    function_declarations=[
        order_tool,
        classify_tool,
        refund_tool,
        policy_tool,
    ]
)


# ============================================================
# 3. SAFE TOOL EXECUTION AND RESULT TRACKING
# ============================================================

def execute_tool(name, arguments):
    function = tool_functions.get(name)

    if function is None:
        return {"error": f"Unknown tool: {name}"}

    try:
        return function(**dict(arguments or {}))
    except Exception as error:
        logging.exception("Tool execution failed: %s", name)
        return {"error": str(error)}


def is_tool_error(result):
    return isinstance(result, dict) and "error" in result


def add_policy_sources(policy_sources, results):
    if not isinstance(results, list):
        return

    for item in results:
        if not isinstance(item, dict):
            continue

        source_info = {
            "source": item.get("source", "Unknown"),
            "chunk_id": item.get("chunk_id", "Unknown"),
            "similarity": item.get("similarity"),
        }

        if source_info not in policy_sources:
            policy_sources.append(source_info)


# ============================================================
# 4. GEMINI RETRY HANDLING
# ============================================================


def is_quota_error(error):
    error_text = str(error).upper()
    return (
        "GENERATEREQUESTSPERDAY" in error_text
        or "REQUESTS PER DAY" in error_text
        or "DAILY QUOTA" in error_text
        or "GENERATE_CONTENT_FREE_TIER_REQUESTS" in error_text
        or (
            "429" in error_text
            and "RESOURCE_EXHAUSTED" in error_text
        )
    )


def is_temporary_error(error):
    error_text = str(error).upper()
    return (
        "503" in error_text
        or "UNAVAILABLE" in error_text
        or "SERVICE INTERNAL" in error_text
    )


def generate_content_with_retry(contents):
    global DAILY_QUOTA_EXHAUSTED
    global GEMINI_TEMPORARILY_UNAVAILABLE

    if DAILY_QUOTA_EXHAUSTED:
        raise RuntimeError("Gemini daily quota exhausted.")

    if GEMINI_TEMPORARILY_UNAVAILABLE:
        raise RuntimeError(
            "Gemini temporarily unavailable. API calls are blocked."
        )

    for attempt in range(1, MAX_API_RETRIES + 1):
        try:
            return client.models.generate_content(
                model=MODEL,
                contents=contents,
                config=types.GenerateContentConfig(
                    tools=[agent_tool],
                    system_instruction=system_prompt,
                    temperature=0.2,
                ),
            )

        except Exception as error:
            if is_quota_error(error):
                DAILY_QUOTA_EXHAUSTED = True
                logging.error("Gemini daily quota exhausted.")
                raise

            if not is_temporary_error(error):
                raise

            if attempt == MAX_API_RETRIES:
                GEMINI_TEMPORARILY_UNAVAILABLE = True

                logging.error(
                    "Gemini unavailable for this ticket after %s attempts.",
                    MAX_API_RETRIES,
                )
                raise

            delay = 2 ** (attempt - 1)

            logging.warning(
                "Gemini temporarily unavailable. Retry %s/%s in %s sec.",
                attempt,
                MAX_API_RETRIES,
                delay,
            )

            time.sleep(delay)



# ============================================================
# 5. DETERMINISTIC PRE-CHECKS
#    These guarantee required tools are run even if the model
#    forgets to request them.
# ============================================================

def run_required_checks(ticket, priority):
    text = get_ticket_text(ticket)
    order_id = str(ticket.get("order_id") or "").strip()

    findings = {}
    tools_called = []
    policy_sources = []
    requires_human_review = False
    review_reasons = []

    # Classification is required for every ticket.
    category_result = execute_tool(
        "classify_ticket_category",
        {"text": text},
    )
    tools_called.append("classify_ticket_category")
    findings["category"] = category_result

    if is_tool_error(category_result) or not isinstance(category_result, str):
        requires_human_review = True
        review_reasons.append("Ticket classification failed.")
        category = "other"
    else:
        category = category_result

    # Order lookup for delivery/order tracking requests.
    if needs_order_lookup(text):
        if order_id:
            order_result = execute_tool(
                "lookup_order_status",
                {"order_id": order_id},
            )
            tools_called.append("lookup_order_status")
            findings["order"] = order_result

            if is_tool_error(order_result) or (
                isinstance(order_result, dict)
                and order_result.get("error")
            ):
                requires_human_review = True
                review_reasons.append("Order verification failed.")
        else:
            findings["order"] = {
                "error": "Customer did not provide an order ID."
            }
            requires_human_review = True
            review_reasons.append("Order ID is required for verification.")

    # Individual refund eligibility check.
    if is_refund_request(text):
        if order_id:
            refund_result = execute_tool(
                "check_refund_eligibility",
                {"order_id": order_id},
            )
            tools_called.append("check_refund_eligibility")
            findings["refund"] = refund_result

            if is_tool_error(refund_result) or (
                isinstance(refund_result, dict)
                and refund_result.get("reason") == "Order not found"
            ):
                requires_human_review = True
                review_reasons.append("Refund eligibility could not be verified.")
        else:
            findings["refund"] = {
                "error": "Customer did not provide an order ID."
            }
            requires_human_review = True
            review_reasons.append("Refund eligibility requires an order ID.")

    # Policy retrieval for every policy-related request.
    if needs_policy_lookup(text):
        try:
            policy_result = execute_tool(
                "search_policy_docs",
                {"query": text, "top_k": RAG_TOP_K},
            )
            tools_called.append("search_policy_docs")
            findings["policies"] = policy_result

            if is_tool_error(policy_result):
                global DAILY_QUOTA_EXHAUSTED
                requires_human_review = True
                if is_quota_error(policy_result.get("error", "")):
                    DAILY_QUOTA_EXHAUSTED = True
                    review_reasons.append("Gemini daily quota exhausted.")
                else:
                    review_reasons.append("Policy retrieval failed.")
            elif isinstance(policy_result, list):
                add_policy_sources(policy_sources, policy_result)
                if not policy_result:
                    requires_human_review = True
                    review_reasons.append(
                        "No sufficiently relevant policy information was retrieved."
                    )
            else:
                requires_human_review = True
                review_reasons.append("Policy retrieval returned an invalid result.")

        except Exception as error:
            findings["policies"] = {"error": str(error)}
            requires_human_review = True
            review_reasons.append("Policy retrieval failed.")

    # High-priority security/fraud cases always require human attention.
    high_risk_terms = (
        "fraud", "unauthorized payment", "account hacked",
        "security breach", "account blocked", "duplicate payment",
    )
    if priority == "High" and any(
        term in text.lower() for term in high_risk_terms
    ):
        requires_human_review = True
        review_reasons.append("High-priority security/payment concern.")

    return {
        "category": category,
        "findings": findings,
        "tools_called": tools_called,
        "policy_sources": policy_sources,
        "requires_human_review": requires_human_review,
        "review_reasons": review_reasons,
    }
def clean_customer_reply(reply):
    if not isinstance(reply, str):
        return "Your request has been received and requires support-team review."

    cleaned = reply.strip()

    # Keep only the customer-facing section if present.
    # Supports headings like "## Customer Reply", "**Customer Reply:**",
    # "**Customer Reply**:", "4. Customer Reply:", or inline text.
    heading = re.search(
        r"(?im)^\s*(?:\d+\.\s*)?(?:#{1,6}\s*)?(?:\*\*)?"
        r"Customer Reply"
        r"(?:\s*:\s*\*\*|\*\*\s*:?|\s*:)\s*",
        cleaned,
    )

    if heading:
        cleaned = cleaned[heading.end():].strip()

    # Remove trailing internal reporting sections.
    pattern = (
        r"(?im)^\s*(?:\d+\.\s*)?(?:#{1,6}\s*)?(?:\*\*)?"
        r"(?:Relevant Policy Sources Used|Policy Sources Used|"
        r"Processing Status|Human Review Reasons|Tools Called)"
        r"(?:\s*:\s*\*\*|\*\*\s*:?|\s*:).*$"
    )

    match = re.search(pattern, cleaned)

    if match:
        cleaned = cleaned[:match.start()].rstrip()

    # Remove standalone internal metadata lines (category/priority/status).
    cleaned = re.sub(
        r"(?im)^\s*(?:\d+\.\s*)?(?:\*\*)?"
        r"(?:Ticket Category|Ticket Priority|Processing Status)"
        r"(?:\s*:\s*\*\*|\*\*\s*:?|\s*:).*$",
        "",
        cleaned,
    ).strip()

    return cleaned or (
        "Thank you for contacting support. Your request has been "
        "received and will be reviewed by our support team."
    )

# ============================================================
# 6. MULTI-ROUND GEMINI FUNCTION-CALLING LOOP
# ============================================================

def process_ticket(ticket, priority):
    precheck = run_required_checks(ticket, priority)

    category = precheck["category"]
    findings = precheck["findings"]
    tools_called = list(precheck["tools_called"])
    policy_sources = list(precheck["policy_sources"])
    requires_human_review = precheck["requires_human_review"]
    review_reasons = list(precheck["review_reasons"])

    ticket_text = f"""
CUSTOMER SUPPORT TICKET

Subject: {ticket.get('subject', '')}
Body: {ticket.get('body', '')}
Customer Email: {ticket.get('customer_email', 'Not provided')}
Order ID: {ticket.get('order_id') or 'Not provided'}
Priority: {priority}

VERIFIED PRE-CHECK TOOL RESULTS:
{json.dumps(findings, indent=2, ensure_ascii=False)}

POLICY SOURCES RETRIEVED:
{json.dumps(policy_sources, indent=2, ensure_ascii=False)}

IMPORTANT:
- Use the verified tool results above.
- Do not claim a refund is approved merely because a policy describes eligibility.
- Do not invent a policy if the policy results are empty or contain an error.
- If policy results are missing or insufficient, recommend human review.
- Do not repeat a pre-check tool call with identical arguments.
- Produce a concise, professional customer-facing reply.
"""

    contents = [
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=ticket_text)],
        )
    ]

    final_reply = None
    safety_cap_reached = True
    tool_result_cache = {}

    for round_number in range(1, MAX_TOOL_ROUNDS + 1):
        print(f"\nTool-call round: {round_number}")

        try:
            response = generate_content_with_retry(contents)
        except Exception as error:
            logging.error("Gemini failed for ticket: %s", error)
            if DAILY_QUOTA_EXHAUSTED or is_quota_error(error):
                review_reasons.append("Gemini daily quota exhausted.")
            else:
                review_reasons.append("Gemini response generation failed.")
            return {
                "category": category,
                "priority": priority,
                "tools_called": tools_called,
                "reply": (
                    "We apologize for the inconvenience. "
                    "We could not safely complete your request automatically. "
                    "Your ticket has been flagged for human review."
                ),
                "policy_sources": policy_sources,
                "status": "Needs Human Review",
                "review_reasons": list(dict.fromkeys(review_reasons)),
            }

        function_calls = response.function_calls or []

        if not function_calls:
            final_reply = response.text or (
                "Your ticket requires review by our support team."
            )
            safety_cap_reached = False
            break

        if response.candidates and response.candidates[0].content:
            contents.append(response.candidates[0].content)
        else:
            requires_human_review = True
            review_reasons.append(
                "Gemini returned function calls without conversation content."
            )
            break

        function_response_parts = []

        for function_call in function_calls:
            name = function_call.name
            arguments = dict(function_call.args or {})
            cache_key = (
                name,
                json.dumps(arguments, sort_keys=True, default=str),
            )

            print(f"Calling tool: {name}")
            print(f"Arguments: {arguments}")

            # Reuse identical prior results instead of repeating side effects.
            if cache_key in tool_result_cache:
                result = tool_result_cache[cache_key]
            else:
                result = execute_tool(name, arguments)
                tool_result_cache[cache_key] = result
                tools_called.append(name)

            if name == "classify_ticket_category":
                if isinstance(result, str):
                    category = result
                else:
                    requires_human_review = True
                    review_reasons.append("Additional classification failed.")

            if name == "search_policy_docs":
                if is_tool_error(result):
                    requires_human_review = True
                    review_reasons.append("Additional policy retrieval failed.")
                else:
                    add_policy_sources(policy_sources, result)
                    if not result:
                        requires_human_review = True
                        review_reasons.append(
                            "Policy search returned no relevant documents."
                        )

            if is_tool_error(result):
                requires_human_review = True
                review_reasons.append(f"{name} failed.")

            print(f"Tool result: {result}")

            function_response_parts.append(
                types.Part.from_function_response(
                    name=name,
                    response={"result": result},
                )
            )

        contents.append(
            types.Content(
                role="user",
                parts=function_response_parts,
            )
        )

    if safety_cap_reached:
        requires_human_review = True
        review_reasons.append("Maximum tool-call rounds reached.")
        final_reply = (
            "Your request needs further review by a human support representative. "
            "We are unable to safely complete it automatically."
        )

    # A policy-related ticket must have a successful relevant retrieval.
    if needs_policy_lookup(get_ticket_text(ticket)):
        if not policy_sources:
            requires_human_review = True
            if not any("policy" in r.lower() for r in review_reasons):
                review_reasons.append("No relevant policy source was verified.")

    # Do not allow an automated reply to imply unsupported approval.
    if is_refund_request(get_ticket_text(ticket)):
        refund_result = findings.get("refund")
        if not isinstance(refund_result, dict) or refund_result.get("eligible") is not True:
            requires_human_review = True
            if not any("refund" in r.lower() for r in review_reasons):
                review_reasons.append(
                    "Order is not verified as eligible for a refund."
                )

    if requires_human_review:
        status = "Needs Human Review"
    else:
        status = "Processed"

    return {
        "category": category,
        "priority": priority,
        "tools_called": tools_called,
        "reply": clean_customer_reply(final_reply),
        "policy_sources": policy_sources,
        "status": status,
        "review_reasons": list(dict.fromkeys(review_reasons)),
    }


# ============================================================
# 7. PROCESS ALL TICKETS AND SAVE RESULTS
# ============================================================

def main():
    global GEMINI_TEMPORARILY_UNAVAILABLE

    tickets_file = BASE_DIR / "tickets.json"

    if not tickets_file.exists():
        raise FileNotFoundError("tickets.json was not found.")

    with tickets_file.open("r", encoding="utf-8") as file:
        tickets = json.load(file)

    if not isinstance(tickets, list):
        raise ValueError("tickets.json must contain a JSON list.")

    print("\n===================================")
    print("       TICKETPILOT AI AGENT")
    print("===================================")

    results = []

    for index, ticket in enumerate(tickets, start=1):
        print(f"\n\nTicket {index}: {ticket.get('subject', 'No subject')}")
        print("-----------------------------------")

        priority = detect_ticket_priority(ticket)
        print("Ticket Priority:", priority)

        # Reset temporary unavailability for each new ticket so a transient
        # 503 outage on one ticket does not block subsequent tickets.
        # DAILY_QUOTA_EXHAUSTED remains sticky to avoid wasted API calls.
        GEMINI_TEMPORARILY_UNAVAILABLE = False

        try:
            result = process_ticket(ticket, priority)

        except Exception as error:
            logging.exception(
                "Ticket processing failed: %s",
                ticket.get("subject", "Unknown"),
            )

            result = {
                "category": "Unknown",
                "priority": priority,
                "tools_called": [],
                "reply": (
                    "We apologize for the inconvenience. "
                    "Your ticket has been flagged for human review."
                ),
                "policy_sources": [],
                "status": "Needs Human Review",
                "review_reasons": [str(error)],
            }

        print("\nCategory:", result["category"])
        print("Priority:", result["priority"])
        print("Status:", result["status"])

        print("\nTools Called:")
        for tool_name in result["tools_called"]:
            print("-", tool_name)
        if not result["tools_called"]:
            print("No tools called")

        print("\nDraft Reply:")
        print(result["reply"])

        print("\nPolicy Sources Used:")
        if result["policy_sources"]:
            for source in result["policy_sources"]:
                print(
                    f"- {source['source']} "
                    f"(Chunk {source['chunk_id']}, "
                    f"Similarity: {source['similarity']})"
                )
        else:
            print("No policy documents retrieved.")

        if result.get("review_reasons"):
            print("\nHuman Review Reasons:")
            for reason in result["review_reasons"]:
                print("-", reason)

        results.append(result)

    successful = sum(
        result["status"] == "Processed" for result in results
    )
    needs_review = sum(
        result["status"] == "Needs Human Review" for result in results
    )

    print("\n===================================")
    print("       PROCESSING SUMMARY")
    print("===================================")
    print("Total Tickets:", len(tickets))
    print("Successfully Processed:", successful)
    print("Needs Human Review:", needs_review)

    output_file = BASE_DIR / "processed_tickets.json"
    with output_file.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=4, ensure_ascii=False)

    print("\nProcessed ticket results saved to:", output_file.name)
    print("TicketPilot processing completed!")


# ============================================================
# 8. SAFETY CAP TEST
# ============================================================

def test_safety_cap():
    print("\n===================================")
    print("          SAFETY CAP TEST")
    print("===================================")

    call_count = {"value": 0}

    def fake_generate_content(**kwargs):
        call_count["value"] += 1

        fake_call = SimpleNamespace(
            name="lookup_order_status",
            args={"order_id": "ORD999"},
        )

        fake_candidate = SimpleNamespace(
            content=types.Content(role="model", parts=[]),
        )

        return SimpleNamespace(
            function_calls=[fake_call],
            candidates=[fake_candidate],
            text=None,
        )

    test_ticket = {
        "subject": "Test safety cap",
        "body": "Please check my order.",
        "customer_email": "test@example.com",
        "order_id": "ORD999",
    }

    with patch.object(
        client.models,
        "generate_content",
        side_effect=fake_generate_content,
    ):
        result = process_ticket(test_ticket, "Medium")

    print("API Calls:", call_count["value"])
    print("Final Status:", result["status"])

    assert call_count["value"] == MAX_TOOL_ROUNDS
    assert result["status"] == "Needs Human Review"

    print("\nSAFETY CAP TEST PASSED!")


# ============================================================
# 9. GEMINI 503 HANDLING TEST
# ============================================================

def test_gemini_503_handling():
    global GEMINI_TEMPORARILY_UNAVAILABLE

    print("\nGEMINI 503 ERROR HANDLING TEST")
    GEMINI_TEMPORARILY_UNAVAILABLE = False

    try:
        with patch.object(
            client.models,
            "generate_content",
            side_effect=Exception(
                "503 UNAVAILABLE: Temporary service overload"
            ),
        ) as mock_api:

            try:
                generate_content_with_retry([])
            except Exception as error:
                print("Expected error:", error)

            assert GEMINI_TEMPORARILY_UNAVAILABLE is True
            assert mock_api.call_count == MAX_API_RETRIES

            try:
                generate_content_with_retry([])
                assert False, "Expected RuntimeError was not raised"
            except RuntimeError:
                print("Further API calls successfully blocked.")

            assert mock_api.call_count == MAX_API_RETRIES

        print("503 handling test PASSED!")
        print("API attempts:", mock_api.call_count)

    finally:
        GEMINI_TEMPORARILY_UNAVAILABLE = False
# ============================================================
# 10. ENTRY POINT
# ============================================================

if __name__ == "__main__":
    if "--test-503" in sys.argv:
        test_gemini_503_handling()
    elif "--test-safety-cap" in sys.argv:
        test_safety_cap()
    else:
        main()
