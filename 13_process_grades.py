"""
Process student grades and add classification columns.
Outputs to student_grades_2.csv
"""
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
INPUT_PATH = BASE_DIR / "student_grades.csv"
OUTPUT_PATH = BASE_DIR / "student_grades_2.csv"


def main():
    df = pd.read_csv(INPUT_PATH)
    
    # For finals, normalize to 100-point scale
    df["normalized_grade"] = df.apply(
        lambda row: row["grade"] / 2 if row["exam"] == "Final" else row["grade"],
        axis=1
    )
    
    # Binary passing thresholds
    df["passing_70"] = (df["normalized_grade"] >= 70).astype(int)
    df["passing_80"] = (df["normalized_grade"] >= 80).astype(int)
    df["passing_85"] = (df["normalized_grade"] >= 85).astype(int)
    df["passing_90"] = (df["normalized_grade"] >= 90).astype(int)
    
    # Performance category: exam-specific thresholds
    def classify_performance(row):
        exam = row["exam"]
        grade = row["grade"]
        
        if exam == "Midterm 1":
            if grade < 73:
                return "low"
            elif grade <= 81:
                return "mid"
            else:
                return "high"
        elif exam == "Midterm 2":
            if grade < 64:
                return "low"
            elif grade <= 84:
                return "mid"
            else:
                return "high"
        elif exam == "Final":
            if grade < 138:
                return "low"
            elif grade <= 177:
                return "mid"
            else:
                return "high"
        return "mid"
    
    df["performance"] = df.apply(classify_performance, axis=1)
    
    # Drop temporary normalized column and reorder
    output_cols = ["subject", "exam", "grade", "passing_70", "passing_80", "passing_85", "passing_90", "performance"]
    df_out = df[output_cols]
    
    df_out.to_csv(OUTPUT_PATH, index=False)
    print(f"Saved {len(df_out)} rows to {OUTPUT_PATH}")
    print(f"\nSample:")
    print(df_out.head(10))


if __name__ == "__main__":
    main()
