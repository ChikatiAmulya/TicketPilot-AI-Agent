from policy_retriever import search_policy_docs

# ---------------------------------
# STEP 1: Configuration
# ---------------------------------

SIMILARITY_THRESHOLD = 0.658


test_cases = [
    {
        "name": "Refund Policy Test",
        "query": "My refund has not arrived after 8 business days.",
        "expected_source": "refund_policy.txt"
    },
    {
        "name": "Return Policy Test",
        "query": "I received a damaged product. Can I return it?",
        "expected_source": "return_policy.txt"
    },
    {
        "name": "Shipping Policy Test",
        "query": "How many days does standard shipping take?",
        "expected_source": "shipping_policy.txt"
    },
    {
        "name": "Cancellation Policy Test",
        "query": "Can I cancel my order before it is shipped?",
        "expected_source": "cancellation_policy.txt"
    },
    {
        "name": "Escalation Policy Test",
        "query": "What should happen when a customer reports suspected fraud?",
        "expected_source": "escalation_policy.txt"
    },
    {
        "name": "Warranty Unsupported Test",
        "query": "What is the warranty period for your products?",
        "expected_source": None
    },
    {
        "name": "Wrong Product Unsupported Test",
        "query": "What is the policy for receiving an incorrect product?",
        "expected_source": None
    }
]

# ---------------------------------
# STEP 2: Validation
# ---------------------------------

print("\nTICKETPILOT RAG VALIDATION")
print("=" * 50)

print("Similarity Threshold:", SIMILARITY_THRESHOLD)

passed = 0
failed = 0

for test in test_cases:

    print(f"\nTest: {test['name']}")
    print("-" * 50)

    results = search_policy_docs(
        test["query"],
        top_k=3,
        min_similarity=SIMILARITY_THRESHOLD
    )

    if results:
        for item in results:
            print("Source:", item["source"])
            print("Chunk ID:", item["chunk_id"])
            print("Similarity:", item["similarity"])
            print("Policy:", item["text"])
            print()

    retrieved_sources = [
        item["source"] for item in results
    ]

    expected_source = test["expected_source"]

    if expected_source is None:

        if not results:
            print("Result: PASS")
            print("Action: Human review required.")
            passed += 1
        else:
            print("Result: FAIL")
            print("Unexpected policy retrieved.")
            failed += 1

    else:

        if expected_source in retrieved_sources:
            print("Result: PASS")
            print("Expected policy retrieved.")
            passed += 1
        else:
            print("Result: FAIL")
            print("Expected policy:", expected_source)
            print("Action: Check retrieval threshold.")
            failed += 1

# ---------------------------------
# STEP 3: Final Summary
# ---------------------------------

print("\nFINAL VALIDATION SUMMARY")
print("=" * 50)

print("Total Tests:", len(test_cases))
print("Passed:", passed)
print("Failed:", failed)

if failed == 0:
    print("\nAll RAG validation tests passed!")
else:
    print("\nFurther tuning required.")