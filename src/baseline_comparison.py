
import time
import statistics
from pathlib import Path

import pandas as pd

from semantic_cache import SemanticCache


ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SIMULATED_LLM_LATENCY_MS = 500
NUMBER_OF_RUNS = 10


def main():

    print("Initializing Semantic Cache...")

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

    # Warm-up run (excluded from measurements)
    cache.search(test_question)

    experiment_results = []

    print("\nRunning experiments...")

    for run in range(NUMBER_OF_RUNS):

        # Measure complete cache lookup
        start = time.perf_counter()
        result = cache.search(test_question)
        end = time.perf_counter()

        cache_latency = (end - start) * 1000

        # Simulated normal LLM response
        start = time.perf_counter()
        time.sleep(SIMULATED_LLM_LATENCY_MS / 1000)
        end = time.perf_counter()

        baseline_latency = (end - start) * 1000

        experiment_results.append({
            "run": run + 1,
            "cache_hit": result["hit"],
            "similarity": result["similarity"],
            "cache_latency_ms": cache_latency,
            "baseline_latency_ms": baseline_latency
        })

        print(
            f"Run {run + 1}: "
            f"Cache={cache_latency:.3f} ms | "
            f"Baseline={baseline_latency:.3f} ms"
        )

    # Save individual run results
    results_df = pd.DataFrame(experiment_results)

    details_path = RESULTS_DIR / "baseline_comparison.csv"
    results_df.to_csv(details_path, index=False)

    # Calculate summary metrics
    average_cache = statistics.mean(results_df["cache_latency_ms"])
    average_baseline = statistics.mean(results_df["baseline_latency_ms"])

    time_saved = average_baseline - average_cache

    improvement = (
        time_saved / average_baseline * 100
        if average_baseline > 0 else 0
    )

    speedup = (
        average_baseline / average_cache
        if average_cache > 0 else 0
    )

    summary = pd.DataFrame([{
        "number_of_runs": NUMBER_OF_RUNS,
        "cache_hits": int(results_df["cache_hit"].sum()),
        "cache_hit_rate": results_df["cache_hit"].mean(),
        "average_cache_latency_ms": average_cache,
        "average_baseline_latency_ms": average_baseline,
        "average_time_saved_ms": time_saved,
        "latency_reduction_percent": improvement,
        "speedup": speedup,
        "baseline_type": "Simulated",
        "assumed_baseline_latency_ms": SIMULATED_LLM_LATENCY_MS
    }])

    summary_path = RESULTS_DIR / "baseline_summary.csv"
    summary.to_csv(summary_path, index=False)

    print("\n========== BASELINE COMPARISON ==========")
    print(f"Cache Hits: {int(results_df['cache_hit'].sum())}/{NUMBER_OF_RUNS}")
    print(f"Average Cache Latency: {average_cache:.3f} ms")
    print(f"Average Baseline Latency: {average_baseline:.3f} ms")
    print(f"Latency Reduction: {improvement:.2f}%")
    print(f"Speedup: {speedup:.2f}x")

    print("\nSaved results:")
    print(details_path)
    print(summary_path)

    print("\nNote: Baseline latency is simulated, not measured from a real LLM API.")


if __name__ == "__main__":
    main()
