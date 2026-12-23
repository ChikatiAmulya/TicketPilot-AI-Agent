
import os
import json
import logging
import sys

from types import SimpleNamespace
from unittest.mock import patch

from dotenv import load_dotenv
from google import genai
from google.genai import types

from tools import (
    lookup_order_status,
    classify_ticket_category,
    check_refund_eligibility
)

# -------------------------------
# STEP 1: Configuration
# -------------------------------

MODEL = "gemini-3.8-flash"
MAX_TOOL_ROUNDS = 5

logging.basicConfig(
    level=logging.WARNING,
    format="%(levelname)s: %(message)s"
)

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("Gemini API key not found!")

client = genai.Client(api_key=api_key)


# -------------------------------
# STEP 2: Ticket Priority Detection
# -------------------------------

def detect_ticket_priority(ticket):

    text = (
        ticket["subject"] + " " + ticket["body"]
    ).lower()

    high_priority_keywords = [
        "duplicate payment",
        "fraud",
        "unauthorized payment",
        "account hacked",
        "account blocked",
        "security breach",
        "urgent"
    ]

    medium_priority_keywords = [
        "refund",
        "payment deducted",
        "delivery delayed",
        "order not received",
        "login error",
        "technical issue"
    ]

    if any(keyword in text for keyword in high_priority_keywords):
        return "High"

    elif any(keyword in text for keyword in medium_priority_keywords):
        return "Medium"

    else:
        return "Low"


# -------------------------------
# STEP 3: Register Python Tools
# -------------------------------

tool_functions = {
    "lookup_order_status": lookup_order_status,
    "classify_ticket_category": classify_ticket_category,
    "check_refund_eligibility": check_refund_eligibility
}


# Tool 1: Order lookup

order_tool = types.FunctionDeclaration(
    name="lookup_order_status",
    description="Check the current status of a customer's order.",
    parameters_json_schema={
        "type": "object",
        "properties": {
            "order_id": {
                "type": "string",
                "description": "Customer order ID"
            }
        },
        "required": ["order_id"]
    }
)


# Tool 2: Ticket classification

classify_tool = types.FunctionDeclaration(
    name="classify_ticket_category",
    description=(
        "Classify a customer support ticket into "
        "billing, shipping, bug, or other. "
        "Use this for every ticket."
    ),
    parameters_json_schema={
        "type": "object",
        "properties": {
            "text": {
                "type": "string",
                "description": "Ticket subject and body"
            }
        },
        "required": ["text"]
    }
)


# Tool 3: Refund eligibility

refund_tool = types.FunctionDeclaration(
    name="check_refund_eligibility",
    description=(
        "Check whether an order is eligible for a refund. "
        "Use this when a customer requests a refund "
        "and provides an order ID."
    ),
    parameters_json_schema={
        "type": "object",
        "properties": {
            "order_id": {
                "type": "string",
                "description": "Customer order ID"
            }
        },
        "required": ["order_id"]
    }
)


agent_tool = types.Tool(
    function_declarations=[
        order_tool,
        classify_tool,
        refund_tool
    ]
)


# -------------------------------
# STEP 4: Load System Prompt
# -------------------------------

with open("agent_prompt.txt", "r", encoding="utf-8") as file:
    system_prompt = file.read()


# -------------------------------
# STEP 5: Execute Requested Tool
# -------------------------------

def execute_tool(name, arguments):

    function = tool_functions.get(name)

    if function is None:
        return {"error": f"Unknown tool: {name}"}

    try:
        return function(**dict(arguments or {}))

    except Exception as error:
        logging.exception("Tool execution failed: %s", name)
        return {"error": str(error)}


# -------------------------------
# STEP 6: Multi-round Agent Loop
# -------------------------------

def process_ticket(ticket, priority):

    ticket_text = f"""
    Subject: {ticket['subject']}
    Body: {ticket['body']}
    Customer Email: {ticket['customer_email']}
    Order ID: {ticket.get('order_id', '') or 'Not provided'}
    """

    contents = [
        types.Content(
            role="user",
            parts=[
                types.Part.from_text(text=ticket_text)
            ]
        )
    ]

    tools_called = []
    category = "other"
    final_reply = None

    for round_number in range(1, MAX_TOOL_ROUNDS + 1):

        print(f"\nTool-call round: {round_number}")

        response = client.models.generate_content(
            model=MODEL,
            contents=contents,
            config=types.GenerateContentConfig(
                tools=[agent_tool],
                system_instruction=system_prompt,
                temperature=0.2
            )
        )

        function_calls = response.function_calls

        if not function_calls:

            final_reply = response.text or (
                "Unable to generate a reply."
            )

            break

        contents.append(response.candidates[0].content)

        function_response_parts = []

        for function_call in function_calls:

            name = function_call.name
            arguments = function_call.args or {}

            print(f"Calling tool: {name}")
            print(f"Arguments: {arguments}")

            result = execute_tool(name, arguments)

            tools_called.append(name)

            if name == "classify_ticket_category":
                if isinstance(result, str):
                    category = result

            print(f"Tool result: {result}")

            function_response_parts.append(
                types.Part.from_function_response(
                    name=name,
                    response={"result": result}
                )
            )

        contents.append(
            types.Content(
                role="user",
                parts=function_response_parts
            )
        )

    # -------------------------------
    # STEP 7: Safety Cap
    # -------------------------------

    if final_reply is None:

        logging.warning(
            "Maximum tool rounds reached for: %s",
            ticket["subject"]
        )

        final_reply = (
            "This ticket needs further review by a "
            "human support representative."
        )

    return {
        "category": category,
        "priority": priority,
        "tools_called": tools_called,
        "reply": final_reply,
        "status": (
            "Needs Human Review"
            if final_reply.startswith(
                "This ticket needs further review"
            )
            else "Processed"
        )
    }


# -------------------------------
# STEP 8: Process All Tickets
# -------------------------------

def main():

    with open("tickets.json", "r", encoding="utf-8") as file:
        tickets = json.load(file)

    print("\n===================================")
    print("     TICKETPILOT AI AGENT")
    print("===================================")

    results = []

    for index, ticket in enumerate(tickets, start=1):

        print(f"\n\nTicket {index}: {ticket['subject']}")
        print("-----------------------------------")

        priority = detect_ticket_priority(ticket)

        print("Ticket Priority:", priority)

        try:

            result = process_ticket(ticket, priority)

        except Exception as error:

            logging.error(
                "Failed to process ticket %s: %s",
                ticket["subject"],
                error
            )

            result = {
                "category": "Unknown",
                "priority": priority,
                "tools_called": [],
                "reply": (
                    "We apologize for the inconvenience. "
                    "Our AI support system is temporarily unavailable. "
                    "Your ticket has been flagged for human review."
                ),
                "status": "Needs Human Review"
            }

            print("\nAPI Error:", error)
            print("Ticket marked for human review.")

        print("\nCategory:", result["category"])
        print("Priority:", result["priority"])
        print("Status:", result["status"])

        print("\nTools Called:")

        if result["tools_called"]:

            for tool_name in result["tools_called"]:
                print("-", tool_name)

        else:
            print("No tools called")

        print("\nDraft Reply:")
        print(result["reply"])

        results.append(result)

        print("\n===================================")

    # -------------------------------
    # STEP 9: Processing Summary
    # -------------------------------

    successful = sum(
        1 for result in results
        if result["status"] == "Processed"
    )

    failed = sum(
        1 for result in results
        if result["status"] == "Needs Human Review"
    )

    print("\n===================================")
    print("       PROCESSING SUMMARY")
    print("===================================")

    print("Total Tickets:", len(tickets))
    print("Successfully Processed:", successful)
    print("Needs Human Review:", failed)

    # Save results

    with open(
        "processed_tickets.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nProcessed ticket results saved successfully!")
    print("\nTicketPilot processing completed!")


# -------------------------------
# STEP 10: Safety Cap Test
# -------------------------------

def test_safety_cap():

    print("\n===================================")
    print("     SAFETY CAP TEST")
    print("===================================")

    call_count = {"value": 0}

    def fake_generate_content(**kwargs):

        call_count["value"] += 1

        fake_call = SimpleNamespace(
            name="lookup_order_status",
            args={"order_id": "ORD999"}
        )

        fake_candidate = SimpleNamespace(
            content=types.Content(
                role="model",
                parts=[]
            )
        )

        return SimpleNamespace(
            function_calls=[fake_call],
            candidates=[fake_candidate],
            text=None
        )

    test_ticket = {
        "subject": "Test safety cap",
        "body": "Please check my order.",
        "customer_email": "test@example.com",
        "order_id": "ORD999"
    }

    with patch.object(
        client.models,
        "generate_content",
        side_effect=fake_generate_content
    ):

        result = process_ticket(
            test_ticket,
            "Medium"
        )

    print("\nAPI Calls:", call_count["value"])
    print("Final Status:", result["status"])
    print("Final Reply:", result["reply"])

    assert call_count["value"] == MAX_TOOL_ROUNDS, (
        "Safety cap failed: incorrect number of rounds!"
    )

    assert result["status"] == "Needs Human Review", (
        "Safety cap failed: ticket was not flagged!"
    )

    print("\nSAFETY CAP TEST PASSED!")
    print("Maximum tool-call rounds:", MAX_TOOL_ROUNDS)


# -------------------------------
# STEP 11: Program Execution
# -------------------------------

if __name__ == "__main__":

    if "--test-safety-cap" in sys.argv:

        test_safety_cap()

    else:

        main()
