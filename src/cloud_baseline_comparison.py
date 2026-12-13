import csv
import numpy as np
from pathlib import Path

data = np.load("data/cloud_embeddings_10k.npz")

q1 = data["q1_embeddings"]
q2 = data["q2_embeddings"]
labels = data["labels"].astype(bool)

similarities = np.sum(q1 * q2, axis=1)

thresholds = [0.70, 0.75, 0.80, 0.85, 0.90]
baseline_calls = len(labels)

rows = []

for threshold in thresholds:
    hits = similarities >= threshold

    correct_hits = int(np.sum(hits & labels))
    false_hits = int(np.sum(hits & ~labels))
    total_hits = int(np.sum(hits))

    rows.append({
        "threshold": threshold,
        "baseline_llm_calls": baseline_calls,
        "cache_llm_calls": baseline_calls - total_hits,
        "total_cache_hits": total_hits,
        "correct_hits": correct_hits,
        "false_hits": false_hits,
        "correct_avoided_calls": correct_hits,
        "correct_call_reduction_percent":
            round(correct_hits / baseline_calls * 100, 2),
        "false_hit_rate_percent":
            round(false_hits / total_hits * 100, 2)
            if total_hits else 0
    })

output = Path("results/cloud_baseline_comparison.csv")

with output.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print("BASELINE VS SEMANTIC CACHE - AWS EC2")
print("Total queries:", baseline_calls)

for row in rows:
    print(row)

print("\nResults saved:", output)
print("Execution completed on AWS EC2.")
