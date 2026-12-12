
import faiss
import numpy as np
import time
from sentence_transformers import SentenceTransformer


class SemanticCache:

    def __init__(self, model_name="sentence-transformers/all-MiniLM-L6-v2",
                 threshold=0.80):

        print("Loading embedding model...")
        self.model = SentenceTransformer(model_name)

        self.threshold = threshold
        self.dimension = 384

        self.index = faiss.IndexFlatIP(self.dimension)
        self.cache = []

        print("Semantic Cache initialized successfully!")

    def add(self, question, answer):

        embedding = self.model.encode(
            [question],
            convert_to_numpy=True,
            normalize_embeddings=True
        ).astype("float32")

        self.index.add(embedding)

        self.cache.append({
            "question": question,
            "answer": answer
        })

        print(f"Cached: {question}")

    def search(self, question):

        if self.index.ntotal == 0:
            return {
                "hit": False,
                "answer": None,
                "similarity": 0.0,
                "embedding_latency_ms": 0.0,
                "faiss_latency_ms": 0.0,
                "total_lookup_latency_ms": 0.0
            }

        # Measure embedding generation time
        embedding_start = time.perf_counter()

        embedding = self.model.encode(
            [question],
            convert_to_numpy=True,
            normalize_embeddings=True
        ).astype("float32")

        embedding_end = time.perf_counter()

        embedding_latency = (
            embedding_end - embedding_start
        ) * 1000

        # Measure FAISS search time
        search_start = time.perf_counter()

        scores, indices = self.index.search(embedding, 1)

        search_end = time.perf_counter()

        faiss_latency = (
            search_end - search_start
        ) * 1000

        total_latency = embedding_latency + faiss_latency

        similarity = float(scores[0][0])
        best_index = int(indices[0][0])

        hit = similarity >= self.threshold

        return {
            "hit": hit,
            "answer": self.cache[best_index]["answer"] if hit else None,
            "similarity": similarity,
            "matched_question": self.cache[best_index]["question"],
            "embedding_latency_ms": embedding_latency,
            "faiss_latency_ms": faiss_latency,
            "total_lookup_latency_ms": total_latency
        }


if __name__ == "__main__":

    cache = SemanticCache(threshold=0.79)

    cache.add(
        "How can I learn Python programming?",
        "Start with Python basics and practice writing small programs."
    )

    cache.add(
        "What is machine learning?",
        "Machine learning allows computers to learn patterns from data."
    )

    test_question = "What is the best way to study Python?"

    result = cache.search(test_question)

    print("\n========== SEARCH RESULT ==========")
    print("Question:", test_question)
    print("Cache Hit:", result["hit"])
    print("Similarity:", round(result["similarity"], 3))
    print("Matched Question:", result.get("matched_question"))
    print("Returned Answer:", result["answer"])

    print("\n========== LATENCY RESULTS ==========")
    print(f"Embedding Latency: {result['embedding_latency_ms']:.3f} ms")
    print(f"FAISS Search Latency: {result['faiss_latency_ms']:.3f} ms")
    print(f"Total Lookup Latency: {result['total_lookup_latency_ms']:.3f} ms")
