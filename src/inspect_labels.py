import pandas as pd
import numpy as np

DATA_PATH = "data/WELFake_Dataset.csv"

def main():
    df = pd.read_csv(DATA_PATH)
    print("=== BASIC INFO ===")
    print("Shape:", df.shape)
    print("Columns:", list(df.columns))
    print("\nMissing values:\n", df.isnull().sum())
    print("\nLabel counts:\n", df["label"].value_counts(dropna=False))

    word_counts = df["text"].fillna("").astype(str).str.split().str.len()
    print("\n=== TEXT WORD COUNT STATS ===")
    print(word_counts.describe(percentiles=[0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]))
    print("Rows with < 50 words:", (word_counts < 50).sum())
    print("\nExact duplicate texts:", df["text"].duplicated().sum())

    for lbl in sorted(df["label"].dropna().unique()):
        print(f"\n================ SAMPLE: LABEL {lbl} (20 rows) ================")
        sample = df[df["label"] == lbl].sample(20, random_state=42)
        for idx, row in sample.iterrows():
            title = str(row.get("title", ""))[:100].replace("\n", " ")
            text = str(row.get("text", ""))[:140].replace("\n", " ")
            print(f"[{idx}] TITLE: {title} | TEXT: {text}...")

if __name__ == "__main__":
    main()
