"""
Apply processing to filtered_data with robust EDA pipeline.
Only processes EDA with artifact removal and filtering.
Other sensors (BVP, HR, TEMP, ACC) are copied as-is.
"""
import os
import numpy as np
import pandas as pd
from scipy import signal
from pathlib import Path

# Configuration
CROPPED_DATA_DIR = r"c:\Users\rivaa\Documents\_MEDICAL TECHNOLOGY\Semester 5\ML bang-bang\FINAL PROJECT\cropped_data"
OUTPUT_DIR = r"c:\Users\rivaa\Documents\_MEDICAL TECHNOLOGY\Semester 5\ML bang-bang\FINAL PROJECT\filtered_data"

# Sensors to copy as-is (no processing)
NO_FILTER_SENSORS = ["HR", "TEMP", "ACC", "BVP"]

def design_butterworth_filter(fs, hp, lp, order=4):
    """Design a Butterworth bandpass filter."""
    nyquist = fs / 2
    
    # Normalize frequencies to Nyquist frequency
    low = hp / nyquist
    high = lp / nyquist
    
    # Ensure frequencies are valid
    low = max(0.001, min(low, 0.999))
    high = max(low + 0.001, min(high, 0.999))
    
    # Design filter
    b, a = signal.butter(order, [low, high], btype='band')
    return b, a

def apply_bandpass(sig, hp, lp, fs, order=4):
    """Apply bandpass filter to signal."""
    b, a = design_butterworth_filter(fs, hp, lp, order)
    if np.all(np.isfinite(sig)):
        return signal.filtfilt(b, a, sig)
    else:
        mask = np.isfinite(sig)
        sig_filtered = np.full_like(sig, np.nan)
        if np.any(mask):
            sig_filtered[mask] = signal.filtfilt(b, a, sig[mask])
        return sig_filtered

def despike_eda(eda_raw, kernel_size=5):
    """
    Remove discrete spikes from EDA using multiple detection methods.
    A spike is defined as a sudden deviation from surrounding values.
    """
    eda_raw = np.asarray(eda_raw, dtype=float)
    spike_mask = np.zeros(len(eda_raw), dtype=bool)
    
    # Method 1: Median filter - detect samples that deviate from median smoothed version
    eda_median = signal.medfilt(eda_raw, kernel_size=kernel_size)
    deviation = np.abs(eda_raw - eda_median)
    
    # Calculate threshold as multiple of MAD (Median Absolute Deviation)
    mad = np.median(np.abs(deviation - np.median(deviation)))
    threshold_mad = 2.0 * mad if mad > 0 else np.std(eda_raw) * 1.5
    
    spike_mask |= (deviation > threshold_mad)
    
    # Method 2: First derivative - detect sudden jumps
    if len(eda_raw) > 1:
        first_diff = np.abs(np.diff(eda_raw, prepend=eda_raw[0]))
        diff_threshold = np.mean(first_diff) + 3.0 * np.std(first_diff)
        spike_mask |= (first_diff > diff_threshold)
    
    # Method 3: Second derivative - detect sharp peaks
    if len(eda_raw) > 2:
        second_diff = np.abs(np.diff(eda_raw, n=2, prepend=[eda_raw[0], eda_raw[1]]))
        second_threshold = np.mean(second_diff) + 2.5 * np.std(second_diff)
        spike_mask |= (second_diff > second_threshold)
    
    # Dilate spike mask to remove samples adjacent to spikes
    from scipy.ndimage import binary_dilation
    spike_mask = binary_dilation(spike_mask, iterations=1)
    
    # Replace spikes with interpolated values
    eda_despiked = eda_raw.copy()
    if np.any(spike_mask):
        valid_idx = ~spike_mask
        if np.sum(valid_idx) > 1:
            # Interpolate over spikes
            spike_indices = np.where(spike_mask)[0]
            valid_indices = np.where(valid_idx)[0]
            
            for idx in spike_indices:
                # Find nearest valid samples
                if idx < len(eda_raw):
                    eda_despiked[idx] = np.interp(idx, valid_indices, eda_raw[valid_idx])
    
    return eda_despiked, spike_mask

def remove_eda_artifacts(eda_signal, fs=4.0, threshold=5.0):
    """
    Remove extreme outliers and invalid samples.
    Uses multiple detection methods to catch artifacts.
    """
    eda_signal = np.asarray(eda_signal, dtype=float)
    artifact_mask = np.zeros(len(eda_signal), dtype=bool)
    
    # Check 1: Physiological range (0-100 microSiemens)
    artifact_mask |= (eda_signal < 0) | (eda_signal > 100)
    
    # Check 2: Rate of change - detect impossible jumps
    if len(eda_signal) > 1:
        diff = np.abs(np.diff(eda_signal, prepend=eda_signal[0]))
        
        # EDA shouldn't change more than 5 µS per second
        max_per_sample = 5.0 / fs
        artifact_mask |= (diff > max_per_sample)
    
    # Check 3: Outlier detection (IQR method)
    valid_data = eda_signal[~artifact_mask]
    if len(valid_data) > 4:
        q1 = np.percentile(valid_data, 25)
        q3 = np.percentile(valid_data, 75)
        iqr = q3 - q1
        
        lower_bound = q1 - threshold * iqr
        upper_bound = q3 + threshold * iqr
        
        artifact_mask |= (eda_signal < lower_bound) | (eda_signal > upper_bound)
    
    # Check 4: Flatline detection (constant values for too long)
    window = int(fs * 2)  # 2 second window
    if window > 1:
        for i in range(len(eda_signal) - window):
            segment = eda_signal[i:i+window]
            if np.std(segment) < 0.001:  # Nearly flat
                artifact_mask[i:i+window] = True
    
    # Interpolate over artifacts
    eda_clean = eda_signal.copy()
    if np.any(artifact_mask):
        valid_idx = ~artifact_mask
        if np.sum(valid_idx) > 1:
            artifact_idx = np.where(artifact_mask)[0]
            valid_indices = np.where(valid_idx)[0]
            
            for idx in artifact_idx:
                eda_clean[idx] = np.interp(idx, valid_indices, eda_signal[valid_idx])
        else:
            # If too many artifacts, use mean of valid samples
            if np.sum(valid_idx) > 0:
                eda_clean[artifact_mask] = np.mean(eda_signal[valid_idx])
    
    return eda_clean, artifact_mask

def assess_eda_quality(eda_signal):
    """Assess quality of EDA signal (simple quality check)."""
    # Signal is good if it has variation and no excessive noise
    quality_mask = np.ones(len(eda_signal), dtype=bool)
    
    # Check for dead zones (constant values for too long)
    min_variation = 0.01
    if np.std(eda_signal) < min_variation:
        quality_mask[:] = False
    
    return quality_mask

def process_eda_robust(eda_raw, fs=4.0):
    """
    Robust EDA processing pipeline with artifact handling
    """
    # Step 1: Basic quality check
    if np.any(eda_raw < 0) or np.any(eda_raw > 100):
        print("  Warning: EDA values outside physiological range")
    
    # Step 2: Remove discrete artifacts (spikes)
    eda_despiked, spike_mask = despike_eda(eda_raw, kernel_size=5)
    
    # Step 3: Remove extreme outliers
    eda_clean, artifact_mask = remove_eda_artifacts(eda_despiked, fs=fs, threshold=5.0)
    
    # Step 4: Apply band-pass filter
    eda_filtered = apply_bandpass(eda_clean, hp=0.05, lp=1.0, fs=fs)
    
    # Step 5: Preserve baseline (restore original mean)
    original_mean = np.mean(eda_clean)
    eda_filtered = eda_filtered + original_mean
    
    # Step 6: Assess segment quality
    quality_mask = assess_eda_quality(eda_filtered)
    
    # Note: Normalization is done separately in step 10 (normalize_data.py)
    # to keep all sensors consistent
    
    return {
        'filtered': eda_filtered,
        'artifact_mask': artifact_mask,
        'spike_mask': spike_mask,
        'quality_mask': quality_mask,
        'percent_artifacts': np.mean(artifact_mask) * 100
    }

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
    with open(path, 'w') as f:
        f.write(f"{unix_timestamp}\n")
        f.write(f"{fs}\n")
        if sig.ndim == 1:
            for val in sig:
                f.write(f"{val}\n")
        else:
            for row in sig:
                f.write(",".join(str(v) for v in row) + "\n")

# Create output directory
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Process each subject folder
for subject_folder in sorted(os.listdir(CROPPED_DATA_DIR)):
    subject_path = os.path.join(CROPPED_DATA_DIR, subject_folder)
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
        
        # Process EDA with robust pipeline
        eda_file = os.path.join(exam_path, "EDA.csv")
        if os.path.exists(eda_file):
            try:
                # Read EDA signal
                sig, fs, unix_timestamp = read_signal_csv(eda_file)
                
                # Process with robust pipeline
                eda_result = process_eda_robust(sig, fs=fs)
                
                # Write filtered EDA
                output_file = os.path.join(output_exam_path, "EDA.csv")
                write_signal_csv(output_file, eda_result['filtered'], fs, unix_timestamp)
                
                artifact_pct = eda_result['percent_artifacts']
                print(f"  Processed EDA: {artifact_pct:.1f}% artifacts removed ({len(sig)} samples)")
            
            except Exception as e:
                print(f"  Error processing EDA: {e}")
        
        # Copy non-filtered sensors as-is (BVP, HR, TEMP, ACC)
        for sensor in NO_FILTER_SENSORS:
            input_file = os.path.join(exam_path, f"{sensor}.csv")
            output_file = os.path.join(output_exam_path, f"{sensor}.csv")
            
            if not os.path.exists(input_file):
                continue
            
            try:
                # Read signal
                sig, fs, unix_timestamp = read_signal_csv(input_file)
                
                # Copy as-is (no processing)
                write_signal_csv(output_file, sig, fs, unix_timestamp)
                
                print(f"  Copied {sensor} (no processing): ({len(sig)} samples)")
            
            except Exception as e:
                print(f"  Error processing {sensor}: {e}")

print(f"\nFiltering complete! Output saved to: {OUTPUT_DIR}")
