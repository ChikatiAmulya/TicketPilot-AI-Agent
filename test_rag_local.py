
from policy_retriever import (
    load_policy_documents,
    load_embedding_cache,
    chunk_text,
    cosine_similarity
)

print("TICKETPILOT - LOCAL RAG TEST")
print("-" * 40)

# Test 1: Load policy documents
documents = load_policy_documents()
print("\n1. Policy Documents:", len(documents))

for doc in documents:
    print("Source:", doc["source"])
    print("Chunk ID:", doc["chunk_id"])

# Test 2: Text chunking
chunks = chunk_text("This is a sample policy text. " * 100)
print("\n2. Text Chunking:", len(chunks), "chunks")

# Test 3: Embedding cache
cache = load_embedding_cache()
print("\n3. Cached Embeddings:", len(cache))

# Test 4: Cosine similarity
similarity = cosine_similarity(
    [1, 0, 1],
    [1, 0, 1]
)
print("\n4. Cosine Similarity:", similarity)

print("\n" + "-" * 40)
print("LOCAL RAG TEST COMPLETED!")
