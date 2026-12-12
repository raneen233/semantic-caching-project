
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


class SemanticCache:

    def __init__(self, model_name="sentence-transformers/all-MiniLM-L6-v2",
                 threshold=0.80):

        print("Loading embedding model...")
        self.model = SentenceTransformer(model_name)

        self.threshold = threshold

        # Each embedding has 384 dimensions
        self.dimension = 384

        # FAISS index for cosine similarity
        self.index = faiss.IndexFlatIP(self.dimension)

        # Store questions and their answers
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
                "similarity": 0.0
            }

        embedding = self.model.encode(
            [question],
            convert_to_numpy=True,
            normalize_embeddings=True
        ).astype("float32")

        scores, indices = self.index.search(embedding, 1)

        similarity = float(scores[0][0])
        best_index = int(indices[0][0])

        if similarity >= self.threshold:
            return {
                "hit": True,
                "answer": self.cache[best_index]["answer"],
                "similarity": similarity,
                "matched_question": self.cache[best_index]["question"]
            }

        return {
            "hit": False,
            "answer": None,
            "similarity": similarity,
            "matched_question": self.cache[best_index]["question"]
        }


if __name__ == "__main__":

    cache = SemanticCache(threshold=0.79)

    # Add sample questions and answers
    cache.add(
        "How can I learn Python programming?",
        "Start with Python basics and practice writing small programs."
    )

    cache.add(
        "What is machine learning?",
        "Machine learning allows computers to learn patterns from data."
    )

    # Test a similar question
    test_question = "What is the best way to study Python?"

    result = cache.search(test_question)

    print("\nSearch Result:")
    print("Question:", test_question)
    print("Cache Hit:", result["hit"])
    print("Similarity:", round(result["similarity"], 3))
    print("Matched Question:", result.get("matched_question"))
    print("Returned Answer:", result["answer"])
