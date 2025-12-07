import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parent
files = [
    BASE / "ready_to_train_midterm1.csv",
    BASE / "ready_to_train_midterm2.csv",
    BASE / "ready_to_train_final.csv",
]

dfs = []
for f in files:
    if f.exists():
        df = pd.read_csv(f)
        dfs.append(df)
    else:
        print(f"Missing file: {f}")

if dfs:
    # Align on union of columns to avoid misalignments
    combined = pd.concat(dfs, ignore_index=True, sort=False)
    out_file = BASE / "ready_to_train_combined.csv"
    combined.to_csv(out_file, index=False)
    print(f"Saved combined dataset: {out_file} ({len(combined)} rows, {len(combined.columns)} cols)")
else:
    print("No input files loaded; nothing merged.")