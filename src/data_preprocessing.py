from pathlib import Path
from typing import Optional

import pandas as pd
from datasets import load_dataset

DATA_DIR = Path("data")
PROCESSED_PATH = DATA_DIR / "ledgar_clauses.csv"


def load_ledgar_subset(
    max_train: Optional[int] = 5000,
    max_val: Optional[int] = 2000,
    max_test: Optional[int] = 2000,
) -> pd.DataFrame:
    """
    Load the LEDGAR subset of the LexGLUE dataset and return a pandas DataFrame
    with columns: ['text', 'label', 'split'].

    We optionally subsample each split to keep training time reasonable.
    """
    print("▶ Downloading LEDGAR dataset (lex_glue, 'ledgar') ...")
    ds = load_dataset("lex_glue", "ledgar")  # splits: train, validation, test

    frames = []

    def to_df(split_name: str, max_samples: Optional[int]) -> pd.DataFrame:
        split_ds = ds[split_name]
        df = split_ds.to_pandas()
        # LEDGAR has 'text' (str) and 'label' (int) fields
        df = df[["text", "label"]].copy()
        df["split"] = split_name
        if max_samples is not None and len(df) > max_samples:
            df = df.sample(n=max_samples, random_state=42)
        return df

    frames.append(to_df("train", max_train))
    frames.append(to_df("validation", max_val))
    frames.append(to_df("test", max_test))

    big_df = pd.concat(frames, ignore_index=True)
    print(f"✔ Loaded LEDGAR subset with shape {big_df.shape}")
    return big_df


def build_processed_csv(force_reload: bool = False) -> pd.DataFrame:
    """
    Main entry:
    - If processed CSV exists and force_reload=False → just load it.
    - Else → download LEDGAR, build DataFrame, and save to CSV.
    """
    DATA_DIR.mkdir(exist_ok=True)

    if PROCESSED_PATH.exists() and not force_reload:
        print(f"✔ Found existing processed file at {PROCESSED_PATH}")
        df = pd.read_csv(PROCESSED_PATH)
        print(f"   Shape: {df.shape}")
        return df

    df = load_ledgar_subset()
    df.to_csv(PROCESSED_PATH, index=False)
    print(f"✔ Saved processed data to {PROCESSED_PATH}")
    return df


if __name__ == "__main__":
    df = build_processed_csv(force_reload=False)
    print(df.head())
