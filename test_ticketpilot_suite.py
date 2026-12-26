import json
import shutil
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from google.genai import types

import main as app
import policy_retriever as pr
from tools import (
    check_refund_eligibility,
    classify_ticket_category,
    lookup_order_status,
)


def make_text_response(text):
    return SimpleNamespace(
        function_calls=[],
        candidates=[SimpleNamespace(content=types.Content(role="model", parts=[]))],
        text=text,
    )


def make_tool_call_response(name, args):
    return SimpleNamespace(
        function_calls=[SimpleNamespace(name=name, args=args)],
        candidates=[SimpleNamespace(content=types.Content(role="model", parts=[]))],
        text=None,
    )


@pytest.fixture(autouse=True)
def reset_api_flags():
    app.DAILY_QUOTA_EXHAUSTED = False
    app.GEMINI_TEMPORARILY_UNAVAILABLE = False
    yield
    app.DAILY_QUOTA_EXHAUSTED = False
    app.GEMINI_TEMPORARILY_UNAVAILABLE = False


# ============================================================
# 1. LOCAL TOOL EXECUTION & CORRECTION TESTS
# ============================================================

def test_tool_execution_valid_and_invalid_orders():
    assert lookup_order_status("ORD101") == {"order_id": "ORD101", "status": "Delivered"}
    assert lookup_order_status("ORD999") == {"error": "Order not found"}

    assert check_refund_eligibility("ORD101") == {"order_id": "ORD101", "eligible": True}
    assert check_refund_eligibility("ORD105") == {"order_id": "ORD105", "eligible": False}
    assert check_refund_eligibility("ORD999") == {
        "order_id": "ORD999",
        "eligible": False,
        "reason": "Order not found",
    }

    assert classify_ticket_category("Payment deducted refund not received") == "billing"
    assert classify_ticket_category("My shipping delivery is delayed") == "shipping"
    assert classify_ticket_category("Website login error and crash") == "bug"
    assert classify_ticket_category("General warranty question") == "other"


def test_execute_tool_unknown_and_exception():
    unknown = app.execute_tool("nonexistent_tool", {})
    assert "error" in unknown and "Unknown tool" in unknown["error"]

    with patch.dict(app.tool_functions, {"boom": lambda **_: (_ for _ in ()).throw(ValueError("bad input"))}):
        result = app.execute_tool("boom", {})
    assert result == {"error": "bad input"}


def test_tool_correction_and_loop_caching():
    responses = [
        make_tool_call_response("check_refund_eligibility", {"order_id": "ORD106"}),
        make_tool_call_response("lookup_order_status", {"order_id": "ORD106"}),
        make_tool_call_response("lookup_order_status", {"order_id": "ORD106"}),
        make_text_response("Your order ORD106 is currently Delayed."),
    ]
    ticket = {
        "subject": "App check",
        "body": "Please verify ORD106.",
        "customer_email": "test@example.com",
        "order_id": "ORD106",
    }

    real_lookup = app.tool_functions["lookup_order_status"]
    call_count = {"lookup": 0}

    def counting_lookup(order_id):
        call_count["lookup"] += 1
        return real_lookup(order_id)

    with patch.dict(app.tool_functions, {"lookup_order_status": counting_lookup}), patch.object(
        app.client.models, "generate_content", side_effect=responses
    ):
        result = app.process_ticket(ticket, "Medium")

    assert call_count["lookup"] == 1
    assert "check_refund_eligibility" in result["tools_called"]
    assert "lookup_order_status" in result["tools_called"]
    assert "ORD106" in result["reply"]


# ============================================================
# 2. RAG RETRIEVAL, CACHING, AND POLICY COVERAGE TESTS
# ============================================================

def test_rag_topic_routing_and_multi_topic():
    assert pr.identify_policy_topic("When will my approved refund arrive?") == ["refund_policy.txt"]
    assert pr.identify_policy_topic("Standard shipping time") == ["shipping_policy.txt"]
    assert pr.identify_policy_topic("My product arrived damaged") == ["return_policy.txt"]
    assert pr.identify_policy_topic("I want to speak to a manager.") == ["escalation_policy.txt"]

    dup_topics = pr.identify_policy_topic("Duplicate payment I was charged twice for the same order")
    assert "escalation_policy.txt" in dup_topics
    assert "refund_policy.txt" in dup_topics

    cancel_topics = pr.identify_policy_topic("I want to cancel my order and get a refund")
    assert "cancellation_policy.txt" in cancel_topics
    assert "refund_policy.txt" in cancel_topics

    delayed_refund = pr.identify_policy_topic("My order delivery is delayed and I want a refund")
    assert "refund_policy.txt" in delayed_refund
    assert "shipping_policy.txt" in delayed_refund

    assert pr.identify_policy_topic("What is the product warranty policy?") == []
    assert pr.identify_policy_topic("I received the wrong product") == []


def test_rag_document_loading_and_cache_reuse():
    docs = pr.load_policy_documents()
    cache = pr.load_embedding_cache()

    assert len(docs) == 5
    for doc in docs:
        assert doc["hash"] in cache
        assert cache[doc["hash"]]["source"] == doc["source"]

    with patch.object(pr, "get_embedding") as mock_embed:
        pr.build_policy_index()
        mock_embed.assert_not_called()


def test_rag_search_threshold_and_unsupported_policies():
    fake_cache = {
        "h1": {"source": "refund_policy.txt", "chunk_id": 0, "text": "Refunds take 5-7 days.", "embedding": [1.0, 0.0]},
        "h2": {"source": "shipping_policy.txt", "chunk_id": 0, "text": "Shipping takes 3-5 days.", "embedding": [0.9, 0.4]},
        "h3": {"source": "escalation_policy.txt", "chunk_id": 0, "text": "Escalate urgent issues.", "embedding": [0.652, 0.758]},
    }

    with patch.object(pr, "load_embedding_cache", return_value=fake_cache), patch.object(
        pr, "get_embedding", return_value=[1.0, 0.0]
    ):
        refund = pr.search_policy_docs("refund status", top_k=3, min_similarity=0.62)
        assert [r["source"] for r in refund] == ["refund_policy.txt"]

        shipping = pr.search_policy_docs("shipping delay", top_k=3, min_similarity=0.62)
        assert [r["source"] for r in shipping] == ["shipping_policy.txt"]

        warranty = pr.search_policy_docs("product warranty policy", top_k=3, min_similarity=0.62)
        assert warranty == []

        strict_escalation = pr.search_policy_docs("speak to a manager", top_k=3, min_similarity=0.95)
        assert strict_escalation == []

        rag_validation_escalation = pr.search_policy_docs("suspected fraud", top_k=3, min_similarity=0.658)
        assert [r["source"] for r in rag_validation_escalation] == ["escalation_policy.txt"]


# ============================================================
# 3. SAFETY CAP, 503 RETRY, AND 429 QUOTA TESTS
# ============================================================

def test_safety_cap_stops_at_max_rounds():
    call_count = {"value": 0}

    def fake_generate(**kwargs):
        call_count["value"] += 1
        return make_tool_call_response("lookup_order_status", {"order_id": "ORD999"})

    ticket = {
        "subject": "Safety cap check",
        "body": "Please check my order.",
        "customer_email": "test@example.com",
        "order_id": "ORD999",
    }

    with patch.object(app.client.models, "generate_content", side_effect=fake_generate):
        result = app.process_ticket(ticket, "Medium")

    assert call_count["value"] == app.MAX_TOOL_ROUNDS
    assert result["status"] == "Needs Human Review"
    assert "Maximum tool-call rounds reached." in result["review_reasons"]


def test_gemini_503_retries_and_recovers():
    responses = [
        Exception("503 UNAVAILABLE: Temporary overload"),
        make_text_response("Recovered successfully."),
    ]
    with patch.object(app.time, "sleep") as mock_sleep, patch.object(
        app.client.models, "generate_content", side_effect=responses
    ) as mock_api:
        resp = app.generate_content_with_retry([])

    assert resp.text == "Recovered successfully."
    assert mock_api.call_count == 2
    mock_sleep.assert_called_once_with(1)
    assert app.GEMINI_TEMPORARILY_UNAVAILABLE is False


def test_gemini_503_exhausted_blocks_within_ticket():
    with patch.object(app.time, "sleep"), patch.object(
        app.client.models,
        "generate_content",
        side_effect=Exception("503 UNAVAILABLE: Temporary service overload"),
    ) as mock_api:
        with pytest.raises(Exception, match="503"):
            app.generate_content_with_retry([])
        assert app.GEMINI_TEMPORARILY_UNAVAILABLE is True
        assert mock_api.call_count == app.MAX_API_RETRIES

        with pytest.raises(RuntimeError, match="temporarily unavailable"):
            app.generate_content_with_retry([])
        assert mock_api.call_count == app.MAX_API_RETRIES


def test_gemini_429_quota_blocks_generation_and_embeddings():
    with patch.object(
        app.client.models,
        "generate_content",
        side_effect=Exception("429 RESOURCE_EXHAUSTED: GenerateRequestsPerDay exceeded"),
    ) as mock_api:
        with pytest.raises(Exception, match="429"):
            app.generate_content_with_retry([])

        assert app.DAILY_QUOTA_EXHAUSTED is True
        assert mock_api.call_count == 1

        with pytest.raises(RuntimeError, match="daily quota exhausted"):
            app.generate_content_with_retry([])
        assert mock_api.call_count == 1

    with patch.object(app, "search_policy_docs") as mock_rag:
        rag_result = app.search_policy_for_agent("refund policy")
        assert rag_result == {"error": "Gemini daily quota exhausted."}
        mock_rag.assert_not_called()


# ============================================================
# 4. HUMAN REVIEW FALLBACK & REPLY CLEANING TESTS
# ============================================================

def test_human_review_on_missing_order_id_and_warranty_and_fraud():
    with patch.object(app.client.models, "generate_content", return_value=make_text_response("Under review.")):
        # Missing order ID for refund
        r_missing = app.process_ticket(
            {"subject": "Refund needed", "body": "Please refund my purchase.", "order_id": ""},
            "Medium",
        )
        assert r_missing["status"] == "Needs Human Review"
        assert any("order id" in reason.lower() for reason in r_missing["review_reasons"])

        # Unsupported warranty policy
        with patch.object(app, "search_policy_docs", return_value=[]):
            r_warranty = app.process_ticket(
                {"subject": "General enquiry", "body": "What is your product warranty policy?", "order_id": ""},
                "Low",
            )
        assert r_warranty["status"] == "Needs Human Review"
        assert r_warranty["policy_sources"] == []

        # High-priority duplicate payment
        with patch.object(
            app,
            "search_policy_docs",
            return_value=[{"source": "escalation_policy.txt", "chunk_id": 0, "text": "High priority.", "similarity": 0.72}],
        ):
            r_dup = app.process_ticket(
                {"subject": "Duplicate payment", "body": "I was charged twice.", "order_id": "ORD103"},
                "High",
            )
        assert r_dup["status"] == "Needs Human Review"
        assert "High-priority security/payment concern." in r_dup["review_reasons"]


def test_human_review_reason_added_for_ineligible_refund():
    with patch.object(
        app,
        "search_policy_docs",
        return_value=[{"source": "refund_policy.txt", "chunk_id": 0, "text": "Policy text.", "similarity": 0.70}],
    ), patch.object(
        app.client.models, "generate_content", return_value=make_text_response("Please contact support.")
    ):
        result = app.process_ticket(
            {"subject": "Refund request", "body": "I want a refund for my order.", "order_id": "ORD105"},
            "Medium",
        )

    assert result["status"] == "Needs Human Review"
    assert len(result["review_reasons"]) > 0
    assert any("refund" in r.lower() for r in result["review_reasons"])


def test_clean_customer_reply_handles_leading_internal_status():
    raw = (
        "Processing Status: Processed\n\n"
        "Customer Reply:\n"
        "Hello! Your order ORD101 has been delivered.\n\n"
        "Policy Sources Used:\n"
        "- refund_policy.txt"
    )
    cleaned = app.clean_customer_reply(raw)
    assert cleaned == "Hello! Your order ORD101 has been delivered."

    bold_colon_raw = (
        "**Ticket Category:** Billing  \n"
        "**Ticket Priority:** Medium  \n"
        "**Tools Called:**\n"
        "- classify_ticket_category\n\n"
        "**Customer Reply:**\n"
        "We checked order ORD101. Approved refunds take 5-7 business days.\n\n"
        "**Relevant Policy Sources Used:**\n"
        "- refund_policy.txt (Chunk 0)"
    )
    assert (
        app.clean_customer_reply(bold_colon_raw)
        == "We checked order ORD101. Approved refunds take 5-7 business days."
    )

    inline_raw = (
        "1. **Ticket Category:** Shipping\n"
        "4. **Customer Reply:** Your order ORD102 is shipped.\n"
        "5. **Policy Sources Used:** shipping_policy.txt"
    )
    assert app.clean_customer_reply(inline_raw) == "Your order ORD102 is shipped."


# ============================================================
# 5. COMPLETE 13-TICKET MAIN() PROCESSING TESTS
# ============================================================

def test_main_processes_all_13_tickets_and_recovers_after_failure(tmp_path):
    shutil.copy(app.BASE_DIR / "tickets.json", tmp_path / "tickets.json")

    def fake_search(query, top_k=3, min_similarity=0.62):
        topics = pr.identify_policy_topic(query)
        return [
            {"source": t, "chunk_id": 0, "text": f"Policy content for {t}", "similarity": 0.72}
            for t in topics[:top_k]
        ]

    ticket_calls = {"count": 0}

    def fake_generate(**kwargs):
        ticket_calls["count"] += 1
        if ticket_calls["count"] <= app.MAX_API_RETRIES:
            raise Exception("503 UNAVAILABLE: Temporary outage on ticket 1")
        return make_text_response("Thank you for contacting TicketPilot support.")

    with patch.object(app, "BASE_DIR", tmp_path), patch.object(
        app, "search_policy_docs", side_effect=fake_search
    ), patch.object(app.time, "sleep"), patch.object(
        app.client.models, "generate_content", side_effect=fake_generate
    ):
        app.main()

    output_file = tmp_path / "processed_tickets.json"
    assert output_file.exists()
    results = json.loads(output_file.read_text(encoding="utf-8"))

    assert len(results) == 13
    # Ticket 1 hit 503 -> Needs Human Review, Ticket 2+ still ran (not blocked)
    assert results[0]["status"] == "Needs Human Review"
    assert results[1]["status"] == "Needs Human Review"
    # Ticket 3 (delayed delivery) and Ticket 4 (login error) succeeded after ticket 1's 503 outage
    assert results[2]["status"] == "Processed"
    assert results[3]["status"] == "Processed"
    # Ticket 13 (warranty) should be escalated due to empty policy retrieval
    assert results[12]["status"] == "Needs Human Review"

    for entry in results:
        for key in ("category", "priority", "tools_called", "reply", "policy_sources", "status", "review_reasons"):
            assert key in entry


def test_main_continues_after_unexpected_ticket_exception(tmp_path):
    shutil.copy(app.BASE_DIR / "tickets.json", tmp_path / "tickets.json")

    real_process = app.process_ticket
    seen = {"count": 0}

    def flaky_process(ticket, priority):
        seen["count"] += 1
        if seen["count"] == 2:
            raise ValueError("Unexpected failure on ticket 2")
        return {
            "category": "other",
            "priority": priority,
            "tools_called": [],
            "reply": "Handled.",
            "policy_sources": [],
            "status": "Processed",
            "review_reasons": [],
        }

    with patch.object(app, "BASE_DIR", tmp_path), patch.object(
        app, "process_ticket", side_effect=flaky_process
    ):
        app.main()

    results = json.loads((tmp_path / "processed_tickets.json").read_text(encoding="utf-8"))
    assert len(results) == 13
    assert results[1]["status"] == "Needs Human Review"
    assert "Unexpected failure on ticket 2" in results[1]["review_reasons"]
    assert sum(r["status"] == "Processed" for r in results) == 12


def test_main_stops_api_calls_after_429_quota_exhaustion(tmp_path):
    shutil.copy(app.BASE_DIR / "tickets.json", tmp_path / "tickets.json")

    call_count = {"gen": 0, "embed": 0}

    def fake_search(query, top_k=3, min_similarity=0.62):
        call_count["embed"] += 1
        return [{"source": "refund_policy.txt", "chunk_id": 0, "text": "Refund policy.", "similarity": 0.72}]

    def fake_generate(**kwargs):
        call_count["gen"] += 1
        if call_count["gen"] == 1:
            return make_text_response("First ticket handled.")
        raise Exception("429 RESOURCE_EXHAUSTED: GenerateRequestsPerDay quota exceeded")

    with patch.object(app, "BASE_DIR", tmp_path), patch.object(
        app, "search_policy_docs", side_effect=fake_search
    ), patch.object(app.client.models, "generate_content", side_effect=fake_generate):
        app.main()

    results = json.loads((tmp_path / "processed_tickets.json").read_text(encoding="utf-8"))
    assert len(results) == 13
    assert call_count["gen"] == 2
    assert call_count["embed"] <= 2
    assert results[0]["status"] == "Processed"
    for r in results[1:]:
        assert r["status"] == "Needs Human Review"
        assert "Gemini daily quota exhausted." in r["review_reasons"]
