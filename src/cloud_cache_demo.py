import csv
import time
import numpy as np

THRESHOLD = 0.80
CACHE_SIZE = 1000

print("Loading cloud embeddings...")
data = np.load("data/cloud_embeddings_10k.npz")

q1 = data["q1_embeddings"]
q2 = data["q2_embeddings"]
labels = data["labels"]

print("Loading questions...")
with open("data/qqp_validation.csv", newline="", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    rows = [next(reader) for _ in range(CACHE_SIZE)]

# Build a demo cache using precomputed question embeddings.
cache_vectors = q1[:CACHE_SIZE].copy()
cache_questions = [row["question1"] for row in rows]

# These are placeholders, not real LLM-generated answers.
cache_answers = [
    "DEMO PLACEHOLDER answer for: " + question
    for question in cache_questions
]

print("Cache entries:", len(cache_questions))
print("Embedding dimension:", cache_vectors.shape[1])

# Find a paraphrase example in the prepared dataset.
candidate = None

for i in range(CACHE_SIZE):
    if labels[i] == 1 and float(np.dot(q1[i], q2[i])) >= THRESHOLD:
        candidate = i
        break

if candidate is None:
    print("No suitable paraphrase example found at this threshold.")
    raise SystemExit(0)

query = rows[candidate]["question2"]
query_vector = q2[candidate]

print("\nIncoming query:")
print(query)

start = time.perf_counter()

# Cosine similarity: embeddings are already normalized.
scores = cache_vectors @ query_vector
best_index = int(np.argmax(scores))
best_score = float(scores[best_index])

hit = best_score >= THRESHOLD
elapsed_ms = (time.perf_counter() - start) * 1000

print("\n========== CLOUD CACHE RESULT ==========")
print("Cache hit:", hit)
print("Similarity:", round(best_score, 4))
print("Threshold:", THRESHOLD)
print("Matched question:", cache_questions[best_index])
print("Returned answer:", cache_answers[best_index] if hit else None)
print("Search latency (ms):", round(elapsed_ms, 4))

print("\nNOTE: This is a cache-search demonstration.")
print("Returned answers are placeholders, not real LLM responses.")
print("Embeddings were generated locally and searched on AWS EC2.")
