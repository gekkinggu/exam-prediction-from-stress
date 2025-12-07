import os
import pandas as pd
import numpy as np
from pathlib import Path

# Configuration
RAW_DATA_DIR = r"c:\Users\rivaa\Documents\_MEDICAL TECHNOLOGY\Semester 5\ML bang-bang\FINAL PROJECT\raw_data"
ACTIVE_WINDOWS_FILE = r"c:\Users\rivaa\Documents\_MEDICAL TECHNOLOGY\Semester 5\ML bang-bang\FINAL PROJECT\active_windows.csv"
OUTPUT_DIR = r"c:\Users\rivaa\Documents\_MEDICAL TECHNOLOGY\Semester 5\ML bang-bang\FINAL PROJECT\cropped_data"

# Load active windows
windows_df = pd.read_csv(ACTIVE_WINDOWS_FILE)
windows_dict = {}
for _, row in windows_df.iterrows():
    key = row['file_name']
    windows_dict[key] = (row['beginning_ms'], row['end_ms'])

# Create output directory structure
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Process each subject folder
for subject_folder in sorted(os.listdir(RAW_DATA_DIR)):
    subject_path = os.path.join(RAW_DATA_DIR, subject_folder)
    if not os.path.isdir(subject_path):
        continue
    
    # Process each exam type folder
    for exam_folder in os.listdir(subject_path):
        exam_path = os.path.join(subject_path, exam_folder)
        if not os.path.isdir(exam_path):
            continue
        
        # Create identifier
        identifier = f"{subject_folder}_{exam_folder}"
        
        # Check if window exists
        if identifier not in windows_dict:
            print(f"Warning: No window found for {identifier}")
            continue
        
        beginning_ms, end_ms = windows_dict[identifier]
        
        # Create output folder structure
        output_exam_path = os.path.join(OUTPUT_DIR, subject_folder, exam_folder)
        os.makedirs(output_exam_path, exist_ok=True)
        
        # Process each sensor file (skip IBI, info.txt, tags.csv)
        sensor_files = ['ACC.csv', 'BVP.csv', 'EDA.csv', 'HR.csv', 'TEMP.csv']
        
        for sensor_file in sensor_files:
            input_file = os.path.join(exam_path, sensor_file)
            output_file = os.path.join(output_exam_path, sensor_file)
            
            if not os.path.exists(input_file):
                continue
            
            try:
                # Read file
                df = pd.read_csv(input_file, header=None)
                
                # Extract metadata (take first value if multiple columns)
                unix_timestamp = float(df.iloc[0, 0])
                sampling_rate = float(df.iloc[1, 0])
                
                # Get sensor data
                df_data = df.iloc[2:].reset_index(drop=True)
                
                # Convert milliseconds to sample indices
                start_sample = int((beginning_ms / 1000) * sampling_rate)
                end_sample = int((end_ms / 1000) * sampling_rate)
                
                # Crop data
                df_cropped = df_data.iloc[start_sample:end_sample]
                
                # Write output file with metadata
                with open(output_file, 'w', newline='') as f:
                    f.write(f"{unix_timestamp}\n")
                    f.write(f"{sampling_rate}\n")
                    df_cropped.to_csv(f, header=False, index=False, lineterminator='\n')
                
                print(f"Processed: {identifier}/{sensor_file} - {len(df_cropped)} samples")
            
            except Exception as e:
                print(f"Error processing {input_file}: {e}")

print(f"\nCropping complete! Output saved to: {OUTPUT_DIR}")