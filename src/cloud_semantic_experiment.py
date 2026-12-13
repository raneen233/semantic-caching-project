import csv
import time
import numpy as np
from pathlib import Path

print("Loading embeddings from AWS EC2...")
data = np.load("data/cloud_embeddings_10k.npz")

q1 = data["q1_embeddings"]
q2 = data["q2_embeddings"]
labels = data["labels"].astype(bool)

print("Calculating cosine similarities...")
start = time.time()

similarities = np.sum(q1 * q2, axis=1)

print("Similarity calculation completed.")
print("Pairs:", len(labels))
print("Average similarity:", round(float(np.mean(similarities)), 4))

thresholds = [0.70, 0.75, 0.80, 0.85, 0.90]
results = []

for threshold in thresholds:
    hits = similarities >= threshold

    tp = int(np.sum(hits & labels))
    fp = int(np.sum(hits & ~labels))
    fn = int(np.sum(~hits & labels))

    hit_count = int(np.sum(hits))
    total = len(labels)

    hit_rate = hit_count / total
    precision = tp / hit_count if hit_count else 0
    recall = tp / int(np.sum(labels))
    wrong_hit_rate = fp / hit_count if hit_count else 0

    results.append({
        "threshold": threshold,
        "hit_rate": hit_rate,
        "wrong_hit_rate": wrong_hit_rate,
        "precision": precision,
        "recall": recall,
        "cache_hits": hit_count,
        "correct_hits": tp,
        "wrong_hits": fp
    })

output = Path("results/cloud_threshold_comparison.csv")
output.parent.mkdir(exist_ok=True)

with output.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

print("\nCLOUD EXPERIMENT RESULTS")
for row in results:
    print(
        f"Threshold={row['threshold']:.2f} | "
        f"Hit Rate={row['hit_rate']:.4f} | "
        f"Precision={row['precision']:.4f} | "
        f"Recall={row['recall']:.4f} | "
        f"Wrong Hit Rate={row['wrong_hit_rate']:.4f}"
    )

print("\nExecution time (seconds):", round(time.time() - start, 3))
print("Results saved to:", output)
print("Experiment executed on AWS EC2.")
