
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

THRESHOLDS = np.round(np.arange(0.70, 0.951, 0.05), 2)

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

    # Cosine similarity because embeddings are normalized
    similarities = np.sum(
        embeddings1 * embeddings2,
        axis=1
    )

    print("\nCalculating threshold results...")

    results = []

    for threshold in THRESHOLDS:

        # Predicted cache hit if similarity >= threshold
        predicted_hits = similarities >= threshold

        # Ground truth from QQP labels
        correct_hits = np.sum(predicted_hits & (labels == 1))
        wrong_hits = np.sum(predicted_hits & (labels == 0))

        total_pairs = len(labels)
        total_hits = int(np.sum(predicted_hits))
        total_positive = int(np.sum(labels == 1))
        total_negative = int(np.sum(labels == 0))

        hit_rate = total_hits / total_pairs

        wrong_hit_rate = (
            wrong_hits / total_hits
            if total_hits > 0 else 0.0
        )

        false_positive_rate = (
            wrong_hits / total_negative
            if total_negative > 0 else 0.0
        )

        precision = (
            correct_hits / total_hits
            if total_hits > 0 else 0.0
        )

        recall = (
            correct_hits / total_positive
            if total_positive > 0 else 0.0
        )

        results.append({
            "threshold": threshold,
            "total_pairs": total_pairs,
            "predicted_hits": total_hits,
            "hit_rate": hit_rate,
            "correct_hits": int(correct_hits),
            "wrong_hits": int(wrong_hits),
            "wrong_hit_rate": wrong_hit_rate,
            "false_positive_rate": false_positive_rate,
            "precision": precision,
            "recall": recall
        })

    results_df = pd.DataFrame(results)

    # Save threshold comparison
    output_path = RESULTS_DIR / "threshold_comparison.csv"
    results_df.to_csv(output_path, index=False)

    # Save pair-level predictions for further analysis
    pairs_df = pd.DataFrame({
        "question1": questions1,
        "question2": questions2,
        "label": labels,
        "similarity": similarities
    })

    pairs_path = RESULTS_DIR / "validation_predictions.csv"
    pairs_df.to_csv(pairs_path, index=False)

    print("\n========== THRESHOLD RESULTS ==========")
    print(
        results_df[
            [
                "threshold",
                "hit_rate",
                "wrong_hit_rate",
                "precision",
                "recall"
            ]
        ].to_string(index=False, float_format=lambda x: f"{x:.4f}")
    )

    print("\nSaved results:")
    print(output_path)
    print(pairs_path)

    print("\nExperiment completed successfully!")


if __name__ == "__main__":
    main()
