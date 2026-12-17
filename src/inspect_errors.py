import pandas as pd

df = pd.read_csv("reports/distilbert_errors.csv")
print(f"Total rows: {len(df)} | Columns: {list(df.columns)}\n")
for i, row in df.head(20).iterrows():
    print(f"--- Error #{i+1} ---")
    for col in df.columns:
        val = str(row[col])
        if len(val) > 280:
            val = val[:280] + "..."
        print(f"  {col}: {val}")
