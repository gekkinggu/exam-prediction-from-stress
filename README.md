# Physiological Stress Data Pipeline

End-to-end processing for Empatica E4 exam data (ACC, BVP, EDA, HR, TEMP, IBI) across Midterm 1, Midterm 2, and Final for 10 subjects. The pipeline crops raw signals, filters and normalizes them, extracts windowed features, merges per-exam datasets, and attaches grades for training-ready tables.

## Data layout
- Raw sensors: `raw_data/S{1-10}/{Final|Midterm 1|Midterm 2}/ACC.csv,BVP.csv,EDA.csv,HR.csv,IBI.csv,TEMP.csv,tags.csv,info.txt`
- Sensor CSV format: row1 Unix start timestamp, row2 sampling rate, row3+ samples (ACC has 3 columns). IBI differs (no two-row header).
- Exams start at 9:00 AM; midterms last 1.5h, finals 3h.

## Prerequisites
- Python 3.10+ and `pip install -r requirements.txt` (if you maintain one; otherwise use standard scientific stack: pandas, numpy, scipy, matplotlib)
- Place raw data under `raw_data/` following the layout above.

## Step-by-step pipeline
1) **Crop raw sessions** (uses active windows, skips IBI/info/tags)
	```powershell
	python 5_crop_the_data.py
	```
	Outputs: `cropped_data/S#/Exam/*.csv`

2) **Filter signals** (robust EDA despike/artifact removal/bandpass; copies other sensors)
	```powershell
	python 8_apply_filters.py
	```
	Outputs: `filtered_data/S#/Exam/*.csv`

3) **Normalize** (z-score)
	```powershell
	python 10_normalize_data.py
	```
	Outputs: `normalized_data/S#/Exam/*.csv`

4) **Extract features** (30s windows, 50% overlap; per-sensor features; window IDs reset per subject/exam/sensor)
	```powershell
	python 11_extract_features.py
	```
	Outputs: `extracted_features/{Exam}/{Sensor}.csv`

5) **Merge sensors per exam**
	```powershell
	python 12_merge_features.py
	```
	Outputs: `merged_features/{Exam}/merged.csv`

6) **Process grades** (finals divided by 2 to 100-scale; passing flags 70/80/85/90; exam-specific performance tiers)
	```powershell
	python 13_process_grades.py
	```
	Outputs: `student_grades_2.csv`

7) **Attach grades to features** (per-exam training tables)
	```powershell
	python 14_create_training_data.py
	```
	Outputs: `ready_to_train_midterm1.csv`, `ready_to_train_midterm2.csv`, `ready_to_train_final.csv`

8) **Combine all exams** (optional)
	```powershell
	python - <<'PY'
import pandas as pd
from pathlib import Path
base = Path('.')
files = [base/'ready_to_train_midterm1.csv', base/'ready_to_train_midterm2.csv', base/'ready_to_train_final.csv']
combined = pd.concat([pd.read_csv(f) for f in files], ignore_index=True, sort=False)
combined.to_csv(base/'ready_to_train_combined.csv', index=False)
print('Combined rows', len(combined))
PY
	```

## Key scripts (root)
- `5_crop_the_data.py`: crop raw signals by active windows.
- `8_apply_filters.py`: robust EDA filtering; copies other sensors.
- `10_normalize_data.py`: z-score normalization.
- `11_extract_features.py`: windowed feature extraction per sensor.
- `12_merge_features.py`: per-exam sensor merge.
- `13_process_grades.py`: thresholds and performance tiers.
- `14_create_training_data.py`: join features with grades.
- Plots/utilities: `2_plotter.py`, `3_windower.py`, `4_plot_the_window.py`, `6_data_analysis_for_filter.py`, `7_read_results_of_6.py`, `9_compare_cropped_filtered.py`, `1_check_missing.py`.

## Outputs summary
- Per-sensor features: `extracted_features/{Exam}/{Sensor}.csv`
- Per-exam merged features: `merged_features/{Exam}/merged.csv`
- Training tables: `ready_to_train_midterm1.csv`, `ready_to_train_midterm2.csv`, `ready_to_train_final.csv`, `ready_to_train_combined.csv`
- Grades: `student_grades.csv`, `student_grades_2.csv`

## Conventions
- All files ASCII-only.
- When reading sensor CSVs (except IBI), skip first two rows for timestamp and sampling rate.
- Window IDs reset per subject/exam/sensor in feature extraction.
