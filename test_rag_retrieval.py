
from policy_retriever import (
    build_policy_index,
    search_policy_docs
)

print("TICKETPILOT - RAG RETRIEVAL TEST")
print("=" * 50)

# Build or update policy index
build_policy_index()

# Customer questions and expected policy documents
test_cases = [
    {
        "question": "Can I cancel my order?",
        "expected": "cancellation_policy.txt"
    },
    {
        "question": "When will my approved refund arrive?",
        "expected": "refund_policy.txt"
    },
    {
        "question": "My delivery is delayed. What should I do?",
        "expected": "shipping_policy.txt"
    },
    {
        "question": "Can I return a damaged product?",
        "expected": "return_policy.txt"
    },
    {
        "question": "I want to speak to a manager.",
        "expected": "escalation_policy.txt"
    }
]

passed = 0
failed = 0

for index, test in enumerate(test_cases, start=1):

    print("\n" + "-" * 50)
    print(f"TEST {index}")
    print("Customer:", test["question"])

    results = search_policy_docs(
        test["question"],
        top_k=3,
        min_similarity=0.0
    )

    if not results:
        print("No policy documents retrieved.")
        failed += 1
        continue

    print("\nRetrieved Policies:")

    for result in results:
        print(
            f"\nSource: {result['source']}"
            f"\nChunk ID: {result['chunk_id']}"
            f"\nSimilarity: {result['similarity']}"
        )

    expected = test["expected"]

    if any(result["source"] == expected for result in results):
        print("\nRESULT: PASS")
        passed += 1
    else:
        print("\nRESULT: FAIL")
        print("Expected:", expected)
        failed += 1

print("\n" + "=" * 50)
print("RAG RETRIEVAL TEST SUMMARY")
print("=" * 50)
print("Total Tests:", len(test_cases))
print("Passed:", passed)
print("Failed:", failed)

if failed == 0:
    print("\nALL RETRIEVAL TESTS PASSED!")
else:
    print("\nSOME TESTS NEED IMPROVEMENT.")
