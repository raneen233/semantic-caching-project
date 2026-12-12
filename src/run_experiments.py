
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer


# Project paths
ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "qqp_validation.csv"
RESULTS_DIR = ROOT / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# Experiment settings
SAMPLE_SIZE = 10_000
RANDOM_STATE = 42

THRESHOLDS = np.round(
    np.arange(0.70, 0.951, 0.05), 2
)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def main():

    print("Loading QQP validation dataset...")

    df = pd.read_csv(DATA_PATH)

    # Select a reproducible sample
    sample_size = min(SAMPLE_SIZE, len(df))

    df = df.sample(
        n=sample_size,
        random_state=RANDOM_STATE
    ).reset_index(drop=True)

    print(f"Experiment pairs: {len(df):,}")

    questions1 = df["question1"].astype(str).tolist()
    questions2 = df["question2"].astype(str).tolist()

    labels = df["label"].to_numpy(dtype=int)

    print("\nGround truth distribution:")
    print(f"Duplicate pairs: {np.sum(labels == 1):,}")
    print(f"Non-duplicate pairs: {np.sum(labels == 0):,}")

    print("\nLoading embedding model...")

    model = SentenceTransformer(MODEL_NAME)

    print("\nGenerating embeddings for question1...")

    embeddings1 = model.encode(
        questions1,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    print("\nGenerating embeddings for question2...")

    embeddings2 = model.encode(
        questions2,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    # Cosine similarity for normalized embeddings
    similarities = np.sum(
        embeddings1 * embeddings2,
        axis=1
    )

    print("\nEvaluating thresholds...")

    results = []

    total_pairs = len(labels)
    total_positive = int(np.sum(labels == 1))
    total_negative = int(np.sum(labels == 0))

    for threshold in THRESHOLDS:

        predicted_duplicate = similarities >= threshold

        # Confusion matrix
        correct_acceptances = int(
            np.sum(predicted_duplicate & (labels == 1))
        )

        wrong_acceptances = int(
            np.sum(predicted_duplicate & (labels == 0))
        )

        missed_duplicates = int(
            np.sum(~predicted_duplicate & (labels == 1))
        )

        correct_rejections = int(
            np.sum(~predicted_duplicate & (labels == 0))
        )

        total_accepted = (
            correct_acceptances + wrong_acceptances
        )

        total_rejected = (
            missed_duplicates + correct_rejections
        )

        # Evaluation metrics
        acceptance_rate = total_accepted / total_pairs

        wrong_acceptance_rate = (
            wrong_acceptances / total_accepted
            if total_accepted > 0 else 0.0
        )

        precision = (
            correct_acceptances / total_accepted
            if total_accepted > 0 else 0.0
        )

        recall = (
            correct_acceptances / total_positive
            if total_positive > 0 else 0.0
        )

        false_positive_rate = (
            wrong_acceptances / total_negative
            if total_negative > 0 else 0.0
        )

        specificity = (
            correct_rejections / total_negative
            if total_negative > 0 else 0.0
        )

        f1_score = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0 else 0.0
        )

        results.append({
            "threshold": float(threshold),
            "total_pairs": total_pairs,
            "correct_acceptances": correct_acceptances,
            "wrong_acceptances": wrong_acceptances,
            "missed_duplicates": missed_duplicates,
            "correct_rejections": correct_rejections,
            "total_accepted": total_accepted,
            "total_rejected": total_rejected,
            "acceptance_rate": acceptance_rate,
            "wrong_acceptance_rate": wrong_acceptance_rate,
            "false_positive_rate": false_positive_rate,
            "precision": precision,
            "recall": recall,
            "specificity": specificity,
            "f1_score": f1_score
        })

    results_df = pd.DataFrame(results)

    # Save threshold comparison
    output_path = RESULTS_DIR / "threshold_comparison.csv"

    results_df.to_csv(
        output_path,
        index=False
    )

    # Save pair-level predictions
    pairs_df = pd.DataFrame({
        "question1": questions1,
        "question2": questions2,
        "label": labels,
        "similarity": similarities
    })

    pairs_path = RESULTS_DIR / "validation_predictions.csv"

    pairs_df.to_csv(
        pairs_path,
        index=False
    )

    # Display results
    print("\n========== PAIRWISE EVALUATION ==========")

    display_columns = [
        "threshold",
        "acceptance_rate",
        "wrong_acceptance_rate",
        "precision",
        "recall",
        "f1_score"
    ]

    print(
        results_df[display_columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\n========== DETAILED COUNTS ==========")

    print(
        results_df[
            [
                "threshold",
                "correct_acceptances",
                "wrong_acceptances",
                "missed_duplicates",
                "correct_rejections"
            ]
        ].to_string(index=False)
    )

    print("\nSaved results:")
    print(output_path)
    print(pairs_path)

    print("\nPairwise evaluation completed successfully!")

    print(
        "\nNote: These are QQP pairwise classification metrics, "
        "not operational multi-entry cache hit-rate measurements."
    )


if __name__ == "__main__":
    main()
