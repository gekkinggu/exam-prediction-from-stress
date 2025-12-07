"""
Merge sensor-specific feature CSVs into unified feature matrices.
Outputs to merged_features/{exam}/merged.csv
Rows are aligned by window_id, subject, exam, start_sec, end_sec.
"""
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
EXTRACTED_DIR = BASE_DIR / "extracted_features"
OUTPUT_DIR = BASE_DIR / "merged_features"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

EXAMS = ["Midterm 1", "Midterm 2", "Final"]
SENSORS = ["EDA", "BVP", "ACC", "HR", "TEMP"]


def merge_exam(exam: str):
    exam_dir = EXTRACTED_DIR / exam
    if not exam_dir.exists():
        print(f"Skip {exam}: directory not found")
        return
    
    print(f"Merging {exam}...")
    dfs = []
    for sensor in SENSORS:
        fpath = exam_dir / f"{sensor}.csv"
        if not fpath.exists():
            print(f"  {sensor}: file not found, skipping")
            continue
        df = pd.read_csv(fpath)
        print(f"  {sensor}: {len(df)} rows")
        dfs.append(df)
    
    if not dfs:
        print(f"  No data to merge for {exam}")
        return
    
    # Merge on common columns: window_id, subject, exam, start_sec, end_sec
    merged = dfs[0]
    for df in dfs[1:]:
        merged = pd.merge(
            merged, df,
            on=["window_id", "subject", "exam", "start_sec", "end_sec"],
            how="outer"
        )
    
    out_dir = OUTPUT_DIR / exam
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "merged.csv"
    merged.to_csv(out_path, index=False)
    print(f"  Saved merged: {len(merged)} rows, {len(merged.columns)} columns -> {out_path}\n")


def main():
    for exam in EXAMS:
        merge_exam(exam)


if __name__ == "__main__":
    main()
