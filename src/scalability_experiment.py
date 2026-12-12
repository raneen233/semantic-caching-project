
from pathlib import Path
import gc
import time

import faiss
import numpy as np
import pandas as pd
import psutil
from sentence_transformers import SentenceTransformer


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

TRAIN_PATH = ROOT / "data" / "qqp_train.csv"
VALIDATION_PATH = ROOT / "data" / "qqp_validation.csv"

RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

CACHE_SIZES = [1000, 3000, 5000, 10000]

QUERY_SIZE = 500
BATCH_SIZE = 32
SEARCH_REPEATS = 5

RANDOM_STATE = 42


def get_memory_mb():
    """Return current Python process memory in MB."""
    process = psutil.Process()
    return process.memory_info().rss / (1024 ** 2)


def get_available_ram_mb():
    """Return available system RAM in MB."""
    return psutil.virtual_memory().available / (1024 ** 2)


def main():

    print("========== FAISS SCALABILITY EXPERIMENT ==========")

    # ==========================================
    # 1. LOAD DATA
    # ==========================================

    print("\nLoading datasets...")

    train_df = pd.read_csv(TRAIN_PATH)
    validation_df = pd.read_csv(VALIDATION_PATH)

    train_df = train_df.dropna(
        subset=["question1"]
    )

    validation_df = validation_df.dropna(
        subset=["question2"]
    )

    max_cache_size = min(
        max(CACHE_SIZES),
        len(train_df)
    )

    query_size = min(
        QUERY_SIZE,
        len(validation_df)
    )

    train_sample = train_df.sample(
        n=max_cache_size,
        random_state=RANDOM_STATE
    ).reset_index(drop=True)

    query_sample = validation_df.sample(
        n=query_size,
        random_state=RANDOM_STATE
    ).reset_index(drop=True)

    cache_questions = (
        train_sample["question1"].astype(str).tolist()
    )

    query_questions = (
        query_sample["question2"].astype(str).tolist()
    )

    print(f"Maximum cache candidates: {len(cache_questions):,}")
    print(f"Validation queries: {len(query_questions):,}")

    # ==========================================
    # 2. LOAD MODEL
    # ==========================================

    print("\nLoading Sentence Transformer...")

    model = SentenceTransformer(MODEL_NAME)

    print(f"Process memory after model loading: {get_memory_mb():.2f} MB")

    # ==========================================
    # 3. GENERATE CACHE EMBEDDINGS
    # ==========================================

    print("\nGenerating cache embeddings...")

    embedding_start = time.perf_counter()

    cache_embeddings = model.encode(
        cache_questions,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    ).astype("float32")

    embedding_end = time.perf_counter()

    cache_embedding_time = (
        embedding_end - embedding_start
    ) * 1000

    print(
        f"Cache embedding time: "
        f"{cache_embedding_time:.2f} ms"
    )

    # ==========================================
    # 4. GENERATE QUERY EMBEDDINGS
    # ==========================================

    print("\nGenerating query embeddings...")

    query_embedding_start = time.perf_counter()

    query_embeddings = model.encode(
        query_questions,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    ).astype("float32")

    query_embedding_end = time.perf_counter()

    query_embedding_time = (
        query_embedding_end - query_embedding_start
    ) * 1000

    average_query_embedding_time = (
        query_embedding_time / query_size
    )

    print(
        f"Average query embedding time: "
        f"{average_query_embedding_time:.3f} ms"
    )

    # Model is no longer needed for the index/search tests.
    del model
    gc.collect()

    # ==========================================
    # 5. TEST DIFFERENT INDEX SIZES
    # ==========================================

    results = []

    print("\nStarting scalability tests...")

    for cache_size in CACHE_SIZES:

        if cache_size > len(cache_embeddings):
            continue

        print("\n------------------------------------------")
        print(f"Testing cache size: {cache_size:,}")

        memory_before = get_memory_mb()

        # Build a separate index for each cache size.
        index = faiss.IndexFlatIP(
            cache_embeddings.shape[1]
        )

        build_start = time.perf_counter()

        index.add(
            np.ascontiguousarray(
                cache_embeddings[:cache_size]
            )
        )

        build_end = time.perf_counter()

        index_build_time = (
            build_end - build_start
        ) * 1000

        memory_after_build = get_memory_mb()

        # Warm-up search.
        index.search(
            query_embeddings[:10],
            1
        )

        # Repeat searches for more stable timing.
        search_times = []

        for repeat in range(SEARCH_REPEATS):

            search_start = time.perf_counter()

            index.search(
                query_embeddings,
                1
            )

            search_end = time.perf_counter()

            search_times.append(
                (search_end - search_start) * 1000
            )

        average_search_total = float(
            np.mean(search_times)
        )

        average_search_per_query = (
            average_search_total / query_size
        )

        memory_after_search = get_memory_mb()

        # ======================================
        # SAVE MEASUREMENTS
        # ======================================

        results.append({
            "cache_size": cache_size,
            "query_count": query_size,
            "embedding_dimension": cache_embeddings.shape[1],
            "cache_index_build_time_ms": index_build_time,
            "average_search_total_ms": average_search_total,
            "average_search_latency_per_query_ms":
                average_search_per_query,
            "search_repeats": SEARCH_REPEATS,
            "memory_before_index_mb": memory_before,
            "memory_after_index_mb": memory_after_build,
            "memory_after_search_mb": memory_after_search,
            "available_system_ram_mb":
                get_available_ram_mb()
        })

        print(f"Index entries: {index.ntotal:,}")
        print(f"Index build time: {index_build_time:.3f} ms")
        print(
            f"Average search latency/query: "
            f"{average_search_per_query:.4f} ms"
        )
        print(
            f"Process memory after search: "
            f"{memory_after_search:.2f} MB"
        )
        print(
            f"Available system RAM: "
            f"{get_available_ram_mb():.2f} MB"
        )

        del index
        gc.collect()

    # ==========================================
    # 6. SAVE RESULTS
    # ==========================================

    results_df = pd.DataFrame(results)

    output_path = (
        RESULTS_DIR / "scalability_results.csv"
    )

    results_df.to_csv(
        output_path,
        index=False
    )

    print("\n========== SCALABILITY SUMMARY ==========")

    display_columns = [
        "cache_size",
        "cache_index_build_time_ms",
        "average_search_latency_per_query_ms",
        "memory_after_index_mb",
        "available_system_ram_mb"
    ]

    print(
        results_df[display_columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\n========== EMBEDDING PERFORMANCE ==========")

    print(
        f"Total cache embedding time: "
        f"{cache_embedding_time:.2f} ms"
    )

    print(
        f"Average query embedding time: "
        f"{average_query_embedding_time:.3f} ms"
    )

    print("\nResults saved to:")
    print(output_path)

    print("\nScalability experiment completed successfully!")


if __name__ == "__main__":
    main()
