import os
import re
import html
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from datasketch import MinHash, MinHashLSH

SEED = 42
RAW_PATH = "data/WELFake_Dataset.csv"
OUT_DIR = "data/splits"
MIN_WORDS = 50
LSH_THRESHOLD = 0.85

SOURCE_CUES = [
    r"^[A-Z\s,/.-]{2,40}\s*\(Reuters\)\s*[-–—]?\s*",
    r"\(Reuters\)",
    r"\s*[-–—]\s*The New York Times\b",
    r"\s*[-–—]\s*Breitbart\b",
    r"Featured image via[^\n.]*",
    r"Getty Images",
    r"\bRead more\b[:\s]*",
    r"\(From CNN\)",
    r"@\w+",
    r"^\d+\s+comments\s*",
]
CUE_REGEX = re.compile("|".join(SOURCE_CUES), flags=re.IGNORECASE)
URL_REGEX = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
HTML_REGEX = re.compile(r"<[^>]+>")
WS_REGEX = re.compile(r"\s+")

def clean_text(s: str) -> str:
    s = html.unescape(str(s))
    s = URL_REGEX.sub(" ", s)
    s = HTML_REGEX.sub(" ", s)
    s = CUE_REGEX.sub(" ", s)
    s = WS_REGEX.sub(" ", s).strip()
    return s

def deduplicate_minhash(df: pd.DataFrame, col: str, threshold: float = 0.85) -> pd.DataFrame:
    lsh = MinHashLSH(threshold=threshold, num_perm=64)
    keep_indices = []
    for idx, text in zip(df.index, df[col]):
        tokens = set(text.lower().split()[:150])
        m = MinHash(num_perm=64)
        for t in tokens:
            m.update(t.encode("utf-8"))
        if not lsh.query(m):
            lsh.insert(str(idx), m)
            keep_indices.append(idx)
    return df.loc[keep_indices].copy()

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    df = pd.read_csv(RAW_PATH)
    print(f"Step 1 - Load raw: {len(df)} rows")

    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])

    # Invert WELFake labels so 0 = Fake, 1 = Real
    df["label"] = 1 - df["label"].astype(int)
    df["source_dataset"] = "WELFake"

    # Step 2: Fill missing titles
    df["raw_title"] = df["title"].fillna("").astype(str)
    df["raw_text"] = df["text"].fillna("").astype(str)
    print(f"Step 2 - Fill missing titles: {len(df)} rows")

    # Step 3: Drop missing or short body (< 50 words)
    word_counts = df["raw_text"].str.split().str.len()
    df = df[word_counts >= MIN_WORDS].copy()
    print(f"Step 3 - Drop body < {MIN_WORDS} words: {len(df)} rows")

    # Step 4 & 5: Clean URLs, HTML, whitespace, and source cues
    df["title"] = df["raw_title"].apply(clean_text)
    df["text"] = df["raw_text"].apply(clean_text)
    df = df[df["text"].str.split().str.len() >= MIN_WORDS].copy()
    print(f"Step 4/5 - After cleaning & cue removal: {len(df)} rows")

    # Step 7: Remove exact duplicates on normalised text
    df["_norm"] = df["text"].str.lower()
    df = df.drop_duplicates(subset=["_norm"]).drop(columns=["_norm"]).copy()
    print(f"Step 7 - After exact deduplication: {len(df)} rows")

    # Step 8: Remove near-duplicates via MinHash LSH
    print("Running MinHash near-duplicate removal (this takes ~1-2 min)...")
    df = deduplicate_minhash(df, "text", threshold=LSH_THRESHOLD)
    print(f"Step 8 - After MinHash near-dedup (t={LSH_THRESHOLD}): {len(df)} rows")

    # Stratified 70 / 15 / 15 split
    train_df, temp_df = train_test_split(
        df, test_size=0.30, stratify=df["label"], random_state=SEED
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, stratify=temp_df["label"], random_state=SEED
    )

    cols = ["title", "text", "raw_title", "raw_text", "label", "source_dataset"]
    train_df[cols].to_csv(f"{OUT_DIR}/train.csv", index=False)
    val_df[cols].to_csv(f"{OUT_DIR}/val.csv", index=False)
    test_df[cols].to_csv(f"{OUT_DIR}/test.csv", index=False)

    print("\n=== FINAL SPLITS (0 = Fake, 1 = Real) ===")
    for name, split in [("Train (70%)", train_df), ("Val (15%)", val_df), ("Test (15%)", test_df)]:
        vc = split["label"].value_counts().to_dict()
        print(f"{name}: {len(split)} rows | Fake (0): {vc.get(0, 0)} | Real (1): {vc.get(1, 0)}")

if __name__ == "__main__":
    main()
