
from tools import (
    lookup_order_status,
    classify_ticket_category,
    check_refund_eligibility
)

print("TICKETPILOT - TOOL DECISION CORRECTION TEST")

ticket = {
    "subject": "My package is delayed",
    "body": "My order ORD106 has not arrived. Please check its delivery status.",
    "order_id": "ORD106"
}

# Initial incorrect decision (simulated)
initial_tool = "check_refund_eligibility"

print("\nInitial Tool Decision:", initial_tool)

# Manual correction
corrected_tool = "lookup_order_status"

print("Corrected Tool Decision:", corrected_tool)

# Execute the corrected tool
result = lookup_order_status(ticket["order_id"])

# Verify category
category = classify_ticket_category(
    ticket["subject"] + " " + ticket["body"]
)

print("\nCorrected Category:", category)
print("Tool Result:", result)

# Validation
assert initial_tool != corrected_tool
assert corrected_tool == "lookup_order_status"
assert category == "shipping"
assert result["status"] == "Delayed"

print("\nMANUAL TOOL CORRECTION TEST PASSED!")
