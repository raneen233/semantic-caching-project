
from sentence_transformers import SentenceTransformer
import numpy as np


def main():
    print("Loading Sentence Transformer model...")

    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    questions = [
        "How can I learn Python programming?",
        "What is the best way to study Python?",
        "How do I cook pasta?",
    ]

    print("\nGenerating embeddings...")

    embeddings = model.encode(
        questions,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    print("\nEmbedding test completed!")
    print("Number of questions:", len(questions))
    print("Embeddings shape:", embeddings.shape)
    print("Vector dimensions:", embeddings.shape[1])

    similarity = np.dot(embeddings, embeddings.T)

    print("\nCosine Similarity Matrix:")
    print(np.round(similarity, 3))


if __name__ == "__main__":
    main()
