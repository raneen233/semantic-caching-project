
from pathlib import Path

import pandas as pd
from datasets import load_dataset


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

DATA_DIR.mkdir(parents=True, exist_ok=True)


def main():
    print("Loading Quora Question Pairs dataset...")

    dataset = load_dataset("nyu-mll/glue", "qqp")

    for split in ["train", "validation"]:
        print(f"\nPreparing {split} data...")

        df = dataset[split].to_pandas()

        # Keep only the columns needed for our experiments
        df = df[["question1", "question2", "label"]].copy()

        # Remove rows with missing questions or labels
        df = df.dropna(subset=["question1", "question2", "label"])

        # Remove empty questions
        df = df[
            (df["question1"].str.strip() != "")
            & (df["question2"].str.strip() != "")
        ]

        # Save the cleaned dataset
        output_path = DATA_DIR / f"qqp_{split}.csv"
        df.to_csv(output_path, index=False, encoding="utf-8")

        print(f"Saved: {output_path}")
        print(f"Rows: {len(df):,}")
        print(f"Label distribution:")
        print(df["label"].value_counts().sort_index().to_dict())

    print("\nDataset preparation completed successfully.")


if __name__ == "__main__":
    main()
