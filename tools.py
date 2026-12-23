
# tools.py

# Sample order database
orders = {
    "ORD101": {
        "status": "Delivered",
        "refund_eligible": True
    },
    "ORD102": {
        "status": "Shipped",
        "refund_eligible": False
    },
    "ORD103": {
        "status": "Processing",
        "refund_eligible": True
    },
    "ORD104": {
        "status": "Out for delivery",
        "refund_eligible": False
    },
    "ORD105": {
        "status": "Delivered",
        "refund_eligible": False
    },
    "ORD106": {
        "status": "Delayed",
        "refund_eligible": True
    },
    "ORD107": {
        "status": "Processing",
        "refund_eligible": True
    },
    "ORD108": {
        "status": "Delivered",
        "refund_eligible": True
    }
}


# Tool 1: Look up order status
def lookup_order_status(order_id: str):
    order = orders.get(order_id)

    if order is None:
        return {"error": "Order not found"}

    return {
        "order_id": order_id,
        "status": order["status"]
    }


# Tool 2: Classify ticket category
def classify_ticket_category(text: str):

    text = text.lower()

    billing_words = [
        "payment", "refund", "charged",
        "billing", "deducted", "price"
    ]

    shipping_words = [
        "delivery", "shipping", "tracking",
        "delayed", "package", "delivered"
    ]

    bug_words = [
        "error", "crash", "login",
        "website", "app", "password"
    ]

    if any(word in text for word in billing_words):
        return "billing"

    if any(word in text for word in shipping_words):
        return "shipping"

    if any(word in text for word in bug_words):
        return "bug"

    return "other"


# Tool 3: Check refund eligibility
def check_refund_eligibility(order_id: str):

    order = orders.get(order_id)

    if order is None:
        return {
            "order_id": order_id,
            "eligible": False,
            "reason": "Order not found"
        }

    return {
        "order_id": order_id,
        "eligible": order["refund_eligible"]
    }
