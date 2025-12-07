"""
Merge student grades with feature data to create ready-to-train datasets.
Outputs to ready_to_train_{exam}.csv at top level.
"""
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
MERGED_DIR = BASE_DIR / "merged_features"
GRADES_PATH = BASE_DIR / "student_grades_2.csv"

EXAMS = ["Midterm 1", "Midterm 2", "Final"]


def main():
    grades_df = pd.read_csv(GRADES_PATH)
    
    for exam in EXAMS:
        exam_path = MERGED_DIR / exam / "merged.csv"
        if not exam_path.exists():
            print(f"Skip {exam}: merged features not found")
            continue
        
        features_df = pd.read_csv(exam_path)
        print(f"\n{exam}:")
        print(f"  Features: {len(features_df)} rows, {len(features_df.columns)} columns")
        
        # Get grades for this exam
        exam_grades = grades_df[grades_df["exam"] == exam].copy()
        print(f"  Grades: {len(exam_grades)} rows")
        
        # Merge on subject and exam
        merged = pd.merge(
            features_df,
            exam_grades,
            on=["subject", "exam"],
            how="left"
        )
        
        print(f"  Merged: {len(merged)} rows, {len(merged.columns)} columns")
        
        # Save to top level
        exam_safe = exam.replace(" ", "").lower()
        output_path = BASE_DIR / f"ready_to_train_{exam_safe}.csv"
        merged.to_csv(output_path, index=False)
        print(f"  Saved -> {output_path}")


if __name__ == "__main__":
    main()
