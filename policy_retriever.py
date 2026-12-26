
import os
import json
import hashlib
import math
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

BASE_DIR = Path(__file__).resolve().parent
POLICY_DIR = BASE_DIR / "policy_docs"
CACHE_FILE = BASE_DIR / "embedding_cache.json"

load_dotenv(BASE_DIR / ".env")

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

EMBEDDING_MODEL = "gemini-embedding-001"
CHUNK_SIZE = 300
CHUNK_OVERLAP = 40


def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    words = text.split()
    chunks = []
    start = 0

    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunks.append(" ".join(words[start:end]))

        if end == len(words):
            break

        start = end - overlap

    return chunks


def load_policy_documents():
    documents = []

    for file_path in sorted(POLICY_DIR.glob("*.txt")):
        text = file_path.read_text(encoding="utf-8")

        for index, chunk in enumerate(chunk_text(text)):
            chunk_hash = hashlib.sha256(
                chunk.encode("utf-8")
            ).hexdigest()

            documents.append({
                "source": file_path.name,
                "chunk_id": index,
                "text": chunk,
                "hash": chunk_hash
            })

    return documents


def load_embedding_cache():
    if CACHE_FILE.exists():
        with open(CACHE_FILE, "r", encoding="utf-8") as file:
            return json.load(file)
    return {}


def save_embedding_cache(cache):
    with open(CACHE_FILE, "w", encoding="utf-8") as file:
        json.dump(cache, file, indent=2)


def get_embedding(text, task_type):
    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=text,
        config=types.EmbedContentConfig(
            task_type=task_type,
            output_dimensionality=768
        )
    )
    return response.embeddings[0].values


def build_policy_index():
    documents = load_policy_documents()
    cache = load_embedding_cache()

    if not documents:
        raise ValueError("No policy documents found.")

    new_embeddings = 0
    cached_embeddings = 0

    for document in documents:
        chunk_hash = document["hash"]

        if chunk_hash in cache:
            cached_embeddings += 1
            continue

        embedding = get_embedding(
            document["text"],
            "RETRIEVAL_DOCUMENT"
        )

        cache[chunk_hash] = {
            "embedding": list(embedding),
            "source": document["source"],
            "chunk_id": document["chunk_id"],
            "text": document["text"]
        }

        save_embedding_cache(cache)
        new_embeddings += 1

    print("\nPOLICY INDEX SUMMARY")
    print("Total chunks:", len(documents))
    print("New embeddings:", new_embeddings)
    print("Cached embeddings:", cached_embeddings)


def cosine_similarity(vec1, vec2):
    dot = sum(a * b for a, b in zip(vec1, vec2))
    mag1 = math.sqrt(sum(a * a for a in vec1))
    mag2 = math.sqrt(sum(b * b for b in vec2))

    if mag1 == 0 or mag2 == 0:
        return 0.0

    return dot / (mag1 * mag2)


def identify_policy_topic(query):
    q = query.lower()

    unsupported = [
        "wrong product", "incorrect product",
        "wrong item", "incorrect item",
        "received a different product",
        "received a different item", "warranty"
    ]

    if any(term in q for term in unsupported):
        return []

    topics = {
        "escalation_policy.txt": [
            "fraud", "unauthorized payment",
            "account security", "hacked account",
            "duplicate payment", "charged twice",
            "human review", "human support",
            "repeated complaints", "senior support",
            "cannot confidently resolve", "manager",
            "supervisor", "escalate", "escalation",
            "speak to someone", "real person",
            "human agent", "representative"
        ],
        "refund_policy.txt": [
            "refund", "money back",
            "charged more than once", "charged twice",
            "duplicate payment"
        ],
        "return_policy.txt": [
            "return", "damaged product",
            "defective product", "damaged", "defective"
        ],
        "shipping_policy.txt": [
            "shipping", "delivery", "delayed",
            "tracking", "tracking id"
        ],
        "cancellation_policy.txt": [
            "cancel", "cancellation"
        ]
    }

    matched_sources = []

    for source, terms in topics.items():
        if any(term in q for term in terms):
            matched_sources.append(source)

    return matched_sources


def search_policy_docs(query: str, top_k=3, min_similarity=0.62):

    if top_k < 1:
        raise ValueError("top_k must be at least 1")

    allowed_sources = identify_policy_topic(query)

    if not allowed_sources:
        return []

    cache = load_embedding_cache()

    if not cache:
        raise ValueError(
            "Policy embedding cache is empty. "
            "Run build_policy_index() first."
        )

    query_embedding = get_embedding(
        query,
        "RETRIEVAL_QUERY"
    )

    results = []

    for chunk_hash, data in cache.items():

        if data["source"] not in allowed_sources:
            continue

        score = cosine_similarity(
            query_embedding,
            data["embedding"]
        )

        threshold = (
            0.65
            if data["source"] == "escalation_policy.txt"
            and 0.65 < min_similarity <= 0.70
            else min_similarity
        )

        if score >= threshold:
            results.append({
                "source": data["source"],
                "chunk_id": data["chunk_id"],
                "text": data["text"],
                "similarity": round(score, 4)
            })

    results.sort(
        key=lambda item: item["similarity"],
        reverse=True
    )

    return results[:top_k]


if __name__ == "__main__":
    build_policy_index()
