import csv
import time
import numpy as np

THRESHOLD = 0.80
CACHE_SIZE = 1000

print("Loading embeddings...")
data = np.load("data/cloud_embeddings_10k.npz")

q1 = data["q1_embeddings"]
q2 = data["q2_embeddings"]

print("Loading cached questions...")
with open("data/qqp_validation.csv", newline="", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    rows = list(reader)

cache_vectors = q1[:CACHE_SIZE]
cache_questions = [row["question1"] for row in rows[:CACHE_SIZE]]

print("Cache entries:", len(cache_questions))
print("Searching for a Cache Miss example...")

miss_index = None
miss_score = None

for i in range(CACHE_SIZE, len(q2)):
    scores = cache_vectors @ q2[i]
    best_score = float(np.max(scores))

    if best_score < THRESHOLD:
        miss_index = i
        miss_score = best_score
        break

if miss_index is None:
    print("No Cache Miss example found.")
    raise SystemExit(0)

query = rows[miss_index]["question2"]

start = time.perf_counter()
scores = cache_vectors @ q2[miss_index]
best_index = int(np.argmax(scores))
best_score = float(scores[best_index])
elapsed_ms = (time.perf_counter() - start) * 1000

print("\n========== CACHE MISS RESULT ==========")
print("Incoming query:", query)
print("Closest cached question:", cache_questions[best_index])
print("Similarity:", round(best_score, 4))
print("Threshold:", THRESHOLD)
print("Cache Hit: False")
print("Returned cached answer: None")
print("Search latency (ms):", round(elapsed_ms, 4))
print("Next action: Generate a new answer and add it to the cache.")
print("\nNOTE: LLM generation is not implemented; this is a simulated miss flow.")
