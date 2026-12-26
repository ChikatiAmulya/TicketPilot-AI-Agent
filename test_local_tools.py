
from tools import (
    lookup_order_status,
    classify_ticket_category,
    check_refund_eligibility
)

print("TICKETPILOT - LOCAL TOOLS TEST")
print("-" * 40)

# Test 1: Order status
print("\n1. Order Status:")
print(lookup_order_status("ORD101"))

# Test 2: Ticket classification
print("\n2. Ticket Classification:")
print(classify_ticket_category(
    "My payment was deducted but refund not received"
))

# Test 3: Refund eligibility
print("\n3. Refund Eligibility:")
print(check_refund_eligibility("ORD101"))

# Test 4: Invalid order
print("\n4. Invalid Order:")
print(lookup_order_status("ORD999"))

print("\n" + "-" * 40)
print("LOCAL TOOLS TEST COMPLETED!")
