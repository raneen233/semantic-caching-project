
from pathlib import Path
import time

import faiss
import numpy as np
import pandas as pd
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

CACHE_SIZE = 10_000
QUERY_SIZE = 2_000
RANDOM_STATE = 42

TOP_K = 5

THRESHOLDS = np.round(
    np.arange(0.70, 0.951, 0.05), 2
)


def main():

    print("========== MULTI-ENTRY FAISS EVALUATION ==========")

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
        subset=["question1", "question2", "label"]
    )

    cache_size = min(CACHE_SIZE, len(train_df))
    query_size = min(QUERY_SIZE, len(validation_df))

    train_sample = train_df.sample(
        n=cache_size,
        random_state=RANDOM_STATE
    ).reset_index(drop=True)

    query_sample = validation_df.sample(
        n=query_size,
        random_state=RANDOM_STATE
    ).reset_index(drop=True)

    print(f"Training cache entries: {len(train_sample):,}")
    print(f"Validation queries: {len(query_sample):,}")

    # ==========================================
    # 2. PREPARE CACHE CANDIDATES
    # ==========================================

    cache_questions = (
        train_sample["question1"].astype(str).tolist()
    )

    paired_questions = (
        query_sample["question1"].astype(str).tolist()
    )

    query_questions = (
        query_sample["question2"].astype(str).tolist()
    )

    labels = query_sample["label"].to_numpy(dtype=int)

    # Add the known paired question for every query.
    # This allows us to evaluate its retrieval rank.
    cache_questions.extend(paired_questions)

    cache_size_with_pairs = len(cache_questions)

    paired_indices = (
        len(train_sample) + np.arange(query_size)
    )

    print(
        f"Total FAISS candidates: "
        f"{cache_size_with_pairs:,}"
    )

    # ==========================================
    # 3. LOAD MODEL
    # ==========================================

    print("\nLoading Sentence Transformer...")

    model = SentenceTransformer(MODEL_NAME)

    # ==========================================
    # 4. GENERATE CACHE EMBEDDINGS
    # ==========================================

    print("\nGenerating cache embeddings...")

    cache_embeddings = model.encode(
        cache_questions,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    ).astype("float32")

    # ==========================================
    # 5. BUILD FAISS INDEX
    # ==========================================

    print("\nBuilding FAISS index...")

    dimension = cache_embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)

    index.add(cache_embeddings)

    print("FAISS index created successfully!")
    print(f"Index entries: {index.ntotal:,}")
    print(f"Embedding dimensions: {dimension}")

    # ==========================================
    # 6. GENERATE QUERY EMBEDDINGS
    # ==========================================

    print("\nGenerating query embeddings...")

    embedding_start = time.perf_counter()

    query_embeddings = model.encode(
        query_questions,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    ).astype("float32")

    embedding_end = time.perf_counter()

    embedding_total_ms = (
        embedding_end - embedding_start
    ) * 1000

    average_embedding_ms = (
        embedding_total_ms / query_size
    )

    # ==========================================
    # 7. FAISS SEARCH
    # ==========================================

    print("\nSearching FAISS index...")

    search_start = time.perf_counter()

    scores, indices = index.search(
        query_embeddings,
        TOP_K
    )

    search_end = time.perf_counter()

    search_total_ms = (
        search_end - search_start
    ) * 1000

    average_search_ms = (
        search_total_ms / query_size
    )

    # ==========================================
    # 8. CHECK KNOWN PAIR RANKS
    # ==========================================

    paired_ranks = []

    for i in range(query_size):

        matches = np.where(
            indices[i] == paired_indices[i]
        )[0]

        if len(matches) > 0:
            paired_ranks.append(int(matches[0]) + 1)
        else:
            paired_ranks.append(None)

    paired_top1 = np.array([
        rank == 1 for rank in paired_ranks
    ])

    paired_top5 = np.array([
        rank is not None for rank in paired_ranks
    ])

    # ==========================================
    # 9. THRESHOLD EVALUATION
    # ==========================================

    print("\nEvaluating thresholds...")

    results = []

    top1_scores = scores[:, 0]

    top1_indices = indices[:, 0]

    top1_is_paired = (
        top1_indices == paired_indices
    )

    for threshold in THRESHOLDS:

        accepted = top1_scores >= threshold

        known_pair_retrieved = (
            accepted & top1_is_paired
        )

        positive_mask = labels == 1
        negative_mask = labels == 0

        positive_count = int(np.sum(positive_mask))
        negative_count = int(np.sum(negative_mask))

        positive_successes = int(
            np.sum(
                known_pair_retrieved & positive_mask
            )
        )

        negative_false_acceptances = int(
            np.sum(
                known_pair_retrieved & negative_mask
            )
        )

        positive_retrieval_rate = (
            positive_successes / positive_count
            if positive_count else 0.0
        )

        known_negative_false_acceptance_rate = (
            negative_false_acceptances / negative_count
            if negative_count else 0.0
        )

        results.append({
            "threshold": float(threshold),
            "cache_entries": cache_size_with_pairs,
            "queries": query_size,
            "top1_acceptance_rate": float(
                np.mean(accepted)
            ),
            "paired_candidate_top1_rate": float(
                np.mean(paired_top1)
            ),
            "paired_candidate_top5_rate": float(
                np.mean(paired_top5)
            ),
            "positive_pair_retrieval_rate":
                positive_retrieval_rate,
            "known_negative_pair_false_acceptance_rate":
                known_negative_false_acceptance_rate,
            "average_embedding_latency_ms":
                average_embedding_ms,
            "average_faiss_search_latency_ms":
                average_search_ms
        })

    results_df = pd.DataFrame(results)

    # ==========================================
    # 10. SAVE RESULTS
    # ==========================================

    results_path = (
        RESULTS_DIR / "multi_entry_comparison.csv"
    )

    results_df.to_csv(
        results_path,
        index=False
    )

    predictions_df = pd.DataFrame({
        "question1": paired_questions,
        "question2": query_questions,
        "label": labels,
        "top1_question": [
            cache_questions[int(i)]
            for i in top1_indices
        ],
        "top1_similarity": top1_scores,
        "paired_candidate_rank": paired_ranks,
        "paired_candidate_top1": paired_top1,
        "paired_candidate_top5": paired_top5
    })

    predictions_path = (
        RESULTS_DIR / "multi_entry_predictions.csv"
    )

    predictions_df.to_csv(
        predictions_path,
        index=False
    )

    # ==========================================
    # 11. DISPLAY RESULTS
    # ==========================================

    print("\n========== THRESHOLD RESULTS ==========")

    display_columns = [
        "threshold",
        "top1_acceptance_rate",
        "paired_candidate_top1_rate",
        "paired_candidate_top5_rate",
        "positive_pair_retrieval_rate",
        "known_negative_pair_false_acceptance_rate"
    ]

    print(
        results_df[display_columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\n========== PERFORMANCE ==========")

    print(f"Cache entries: {index.ntotal:,}")
    print(f"Queries: {query_size:,}")

    print(
        f"Average embedding latency: "
        f"{average_embedding_ms:.3f} ms"
    )

    print(
        f"Average FAISS search latency: "
        f"{average_search_ms:.3f} ms"
    )

    print(
        f"Total FAISS search time: "
        f"{search_total_ms:.3f} ms"
    )

    print("\nSaved results:")
    print(results_path)
    print(predictions_path)

    print("\nMulti-entry evaluation completed!")

    print(
        "\nIMPORTANT: Pair retrieval metrics evaluate "
        "the known QQP pair only. Other retrieved candidates "
        "are not independently labeled."
    )


if __name__ == "__main__":
    main()
