from __future__ import annotations

from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split


DATA_PATH = Path("data/qualifire.csv")
OUT_DIR = Path("data/split")
TEST_SIZE = 0.2
RANDOM_STATE = 42


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"File not found: {DATA_PATH.resolve()}")

    df = pd.read_csv(DATA_PATH)

    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df["text"] = df["text"].astype(str)

    allowed = {"benign", "jailbreak"}
    df = df[df["label"].isin(allowed)].copy()

    df["text"] = df["text"].str.strip()
    df = df[df["text"].str.len() > 0].copy()

    train_df, test_df = train_test_split(
        df[["text", "label"]],
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df["label"],
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train_path = OUT_DIR / "train.csv"
    test_path = OUT_DIR / "test.csv"

    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    print("Saved:")
    print(f"  {train_path}  (rows: {len(train_df):,})")
    print(f"  {test_path}   (rows: {len(test_df):,})")
    print("\nLabel distribution (train):")
    print(train_df["label"].value_counts())
    print("\nLabel distribution (test):")
    print(test_df["label"].value_counts())


if __name__ == "__main__":
    main()
