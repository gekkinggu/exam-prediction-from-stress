"""
Apply z-score normalization to filtered_data and save to normalized_data.
Z-score normalization: (x - mean) / std
Applies to all sensors identically.
"""
import os
import numpy as np
from pathlib import Path

# Configuration
FILTERED_DATA_DIR = r"c:\Users\rivaa\Documents\_MEDICAL TECHNOLOGY\Semester 5\ML bang-bang\FINAL PROJECT\filtered_data"
OUTPUT_DIR = r"c:\Users\rivaa\Documents\_MEDICAL TECHNOLOGY\Semester 5\ML bang-bang\FINAL PROJECT\normalized_data"

def read_signal_csv(path):
    """Read CSV while skipping the first two rows."""
    with open(path, 'r') as f:
        lines = f.readlines()
    
    if len(lines) < 3:
        raise ValueError(f"File {path} has less than 3 rows.")
    
    # Parse first two rows manually
    unix_timestamp = float(lines[0].strip().split(',')[0])
    fs_vals = lines[1].strip().split(',')
    fs = float(fs_vals[0])
    
    # Parse data rows
    data_lines = lines[2:]
    parsed_data = []
    for line in data_lines:
        line = line.strip()
        if line:
            vals = [float(v.strip()) for v in line.split(',')]
            parsed_data.append(vals)
    
    if not parsed_data:
        raise ValueError(f"No data found in {path}")
    
    sig = np.array(parsed_data)
    
    # If single column, flatten it
    if sig.shape[1] == 1:
        sig = sig.flatten()
    
    return sig, fs, unix_timestamp

def write_signal_csv(path, sig, fs, unix_timestamp):
    """Write signal to CSV with metadata rows."""
    with open(path, 'w', newline='') as f:
        f.write(f"{unix_timestamp}\n")
        f.write(f"{fs}\n")
        if sig.ndim == 1:
            for val in sig:
                f.write(f"{val}\n")
        else:
            for row in sig:
                f.write(",".join(str(v) for v in row) + "\n")

def zscore_normalize(sig):
    """Apply z-score normalization: (x - mean) / std"""
    if sig.ndim == 1:
        # Single channel
        mean = np.nanmean(sig)
        std = np.nanstd(sig)
        if std == 0 or not np.isfinite(std):
            # If std is zero or invalid, return centered data
            return sig - mean
        return (sig - mean) / std
    else:
        # Multi-channel (ACC) - normalize each channel independently
        sig_normalized = np.zeros_like(sig)
        for ch in range(sig.shape[1]):
            mean = np.nanmean(sig[:, ch])
            std = np.nanstd(sig[:, ch])
            if std == 0 or not np.isfinite(std):
                sig_normalized[:, ch] = sig[:, ch] - mean
            else:
                sig_normalized[:, ch] = (sig[:, ch] - mean) / std
        return sig_normalized

# Create output directory
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Process each subject folder
for subject_folder in sorted(os.listdir(FILTERED_DATA_DIR)):
    subject_path = os.path.join(FILTERED_DATA_DIR, subject_folder)
    if not os.path.isdir(subject_path):
        continue
    
    # Process each exam type folder
    for exam_folder in os.listdir(subject_path):
        exam_path = os.path.join(subject_path, exam_folder)
        if not os.path.isdir(exam_path):
            continue
        
        identifier = f"{subject_folder}_{exam_folder}"
        print(f"Processing: {identifier}")
        
        # Create output folder structure
        output_exam_path = os.path.join(OUTPUT_DIR, subject_folder, exam_folder)
        os.makedirs(output_exam_path, exist_ok=True)
        
        # Process all sensor files
        for sensor_file in os.listdir(exam_path):
            if not sensor_file.endswith('.csv'):
                continue
            
            sensor = sensor_file.replace('.csv', '')
            input_file = os.path.join(exam_path, sensor_file)
            output_file = os.path.join(output_exam_path, sensor_file)
            
            try:
                # Read signal
                sig, fs, unix_timestamp = read_signal_csv(input_file)
                
                # Apply z-score normalization
                sig_normalized = zscore_normalize(sig)
                
                # Write normalized signal
                write_signal_csv(output_file, sig_normalized, fs, unix_timestamp)
                
                if sig.ndim == 1:
                    print(f"  Normalized {sensor}: mean={np.nanmean(sig_normalized):.6f}, std={np.nanstd(sig_normalized):.6f}")
                else:
                    print(f"  Normalized {sensor}: {sig.shape[1]} channels")
            
            except Exception as e:
                print(f"  Error processing {sensor}: {e}")

print(f"\nNormalization complete! Output saved to: {OUTPUT_DIR}")
