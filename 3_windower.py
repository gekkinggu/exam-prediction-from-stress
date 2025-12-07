import os
import pandas as pd
import numpy as np
from pathlib import Path
from scipy.ndimage import binary_closing
from scipy.signal import find_peaks

def remove_isolated_spikes(data, 
                           isolation_window=100,
                           flatness_threshold=0.05,
                           spike_width_threshold=10):
    """
    Pre-filter to remove isolated vertical spikes surrounded by flat data
    
    A spike is "isolated" if:
    1. The data before it is flat (low std, near baseline)
    2. The data after it is flat
    3. The spike itself is very narrow (sudden up-down)
    
    Parameters:
    -----------
    isolation_window : int
        How many points before/after to check for flatness
    flatness_threshold : float
        Relative std threshold (as fraction of data range) for "flat"
    spike_width_threshold : int
        Max width for a "vertical line" spike
    """
    
    cleaned_data = data.copy()
    data_range = np.max(data) - np.min(data)
    
    if data_range == 0:
        return cleaned_data, []
    
    baseline = np.percentile(data, 10)
    
    # Find all peaks
    threshold = np.percentile(data, 80)
    peaks, properties = find_peaks(data, height=threshold, prominence=threshold*0.3)
    
    if len(peaks) == 0:
        return cleaned_data, []
    
    isolated_spikes = []
    
    for peak_idx in peaks:
        # Define windows before and after the peak
        before_start = max(0, peak_idx - isolation_window)
        before_end = max(0, peak_idx - 5)  # Don't include immediate rise
        
        after_start = min(len(data), peak_idx + 5)  # Don't include immediate fall
        after_end = min(len(data), peak_idx + isolation_window)
        
        # Check if there's enough data to analyze
        if before_end <= before_start or after_end <= after_start:
            continue
        
        before_data = data[before_start:before_end]
        after_data = data[after_start:after_end]
        
        # Calculate flatness metrics
        before_std = np. std(before_data)
        after_std = np.std(after_data)
        
        before_mean = np.mean(before_data)
        after_mean = np.mean(after_data)
        
        # Normalized std (relative to data range)
        before_flatness = before_std / (data_range + 1e-10)
        after_flatness = after_std / (data_range + 1e-10)
        
        # Check if before/after regions are near baseline (flat)
        before_near_baseline = before_mean < (baseline + 0.1 * data_range)
        after_near_baseline = after_mean < (baseline + 0.1 * data_range)
        
        # Check spike width (how narrow is the peak?)
        # Find where spike starts rising and stops falling
        spike_start = peak_idx
        for i in range(peak_idx, max(0, peak_idx - 50), -1):
            if data[i] < baseline + 0.2 * data_range:
                spike_start = i
                break
        
        spike_end = peak_idx
        for i in range(peak_idx, min(len(data), peak_idx + 50)):
            if data[i] < baseline + 0.2 * data_range:
                spike_end = i
                break
        
        spike_width = spike_end - spike_start
        
        # Determine if this is an isolated spike
        is_isolated = (
            before_flatness < flatness_threshold and
            after_flatness < flatness_threshold and
            before_near_baseline and
            after_near_baseline and
            spike_width < spike_width_threshold
        )
        
        if is_isolated:
            isolated_spikes.append({
                'index': peak_idx,
                'start': spike_start,
                'end': spike_end,
                'width': spike_width,
                'before_flatness': before_flatness,
                'after_flatness': after_flatness
            })
    
    # Remove isolated spikes by setting them to baseline
    for spike in isolated_spikes:
        # Set the spike region to the local baseline
        local_baseline = np.median(data[max(0, spike['start']-50):spike['start']])
        if np.isnan(local_baseline):
            local_baseline = baseline
        cleaned_data[spike['start']:spike['end']+1] = local_baseline
    
    return cleaned_data, isolated_spikes


def robust_active_window_v3(data, 
                            include_isolated_spikes=False,
                            end_trim_percentile=60,
                            min_activity_density=0.15,
                            prefilter_spikes=True):
    """
    Version 3: Better handling of edge cases with pre-filtering
    """
    
    # STEP 0: Pre-filter isolated spikes if enabled
    if prefilter_spikes:
        isolation_window = min(500, int(len(data) * 0.01))  # 1% of data or 500 points
        spike_width = max(20, int(len(data) * 0.001))  # 0.1% of data or 20 points
        
        data_cleaned, removed_spikes = remove_isolated_spikes(
            data,
            isolation_window=isolation_window,
            flatness_threshold=0.06,  # 6% relative std = flat
            spike_width_threshold=spike_width
        )
        
        if len(removed_spikes) > 0:
            print(f"  Pre-filter removed {len(removed_spikes)} isolated spikes")
    else:
        data_cleaned = data
    
    # Step 1: Initial detection (improved algorithm)
    baseline = np.percentile(data_cleaned, 10)
    noise_std = np.std(data_cleaned[data_cleaned < np.percentile(data_cleaned, 50)])
    
    if noise_std == 0:
        noise_std = np.std(data_cleaned) * 0.1
    
    threshold = baseline + 2.5 * noise_std
    
    active_mask = data_cleaned > threshold
    closing_size = min(500, int(len(data_cleaned) * 0.02))
    closed_mask = binary_closing(active_mask, structure=np.ones(closing_size))
    
    active_indices = np.where(closed_mask)[0]
    if len(active_indices) == 0:
        return None, None
    
    start_idx = active_indices[0]
    end_idx = active_indices[-1]
    
    # Step 2: Check for isolated early spikes (optional)
    if include_isolated_spikes:
        # This parameter name conflicts with the function, skip for now
        pass
    
    # Step 3: Aggressive end trimming
    window_data = data_cleaned[start_idx:end_idx+1]
    
    if len(window_data) == 0:
        return None, None
    
    # Use higher percentile for end threshold (top 40% of activity)
    end_threshold = np.percentile(window_data, end_trim_percentile)
    
    # Additionally ensure we're well above baseline
    baseline_margin = baseline + 0.2 * (np. max(window_data) - baseline)
    end_threshold = max(end_threshold, baseline_margin)
    
    # Scan backwards with sliding window
    scan_window = min(300, int(len(window_data) * 0.03))
    
    if scan_window > 0:
        for i in range(len(window_data) - scan_window, scan_window, -scan_window//2):
            segment = window_data[max(0, i-scan_window):i+scan_window]
            
            if len(segment) > 0 and (np.max(segment) > end_threshold or np.mean(segment) > end_threshold * 0.7):
                # Found real activity
                end_idx = start_idx + i + scan_window
                break
    
    # Step 4: Similar check for start (but less aggressive)
    start_window_size = min(1000, len(window_data)//5)
    if start_window_size > 0:
        start_window = window_data[:start_window_size]
        start_threshold = np.percentile(window_data, 30)  # Lower threshold for start
        
        for i in range(len(start_window)):
            if start_window[i] > start_threshold:
                start_idx = start_idx + i
                break
    
    # Step 5: Final validation
    final_window = data_cleaned[start_idx:end_idx+1]
    
    if len(final_window) == 0:
        return None, None
    
    activity_density = np.sum(final_window > threshold) / len(final_window)
    
    if activity_density < min_activity_density:
        # Still too sparse, try using peak envelope
        peaks, _ = find_peaks(data_cleaned, height=threshold*1.5)
        peaks_in_window = peaks[(peaks >= start_idx) & (peaks <= end_idx)]
        
        if len(peaks_in_window) > 0:
            margin = int(len(data_cleaned) * 0.02)
            start_idx = max(0, peaks_in_window[0] - margin)
            end_idx = min(len(data_cleaned)-1, peaks_in_window[-1] + margin)
    
    # Final sanity check
    window_size = end_idx - start_idx
    if window_size < len(data_cleaned) * 0.01:  # Too small (less than 1%)
        return None, None
    if window_size > len(data_cleaned) * 0.98:  # Too large (more than 98%)
        return None, None
    
    return start_idx, end_idx

# Get the current directory and raw_data folder path
current_dir = Path.cwd()
raw_data_dir = current_dir / "raw_data"

# Target filenames to process (EDA only)
target_files = ["EDA.csv"]

# Store results
results = []

# Iterate through all subject folders (S1 to S10)
for subject_num in range(1, 11):
    subject_dir = raw_data_dir / f"S{subject_num}"
    
    if not subject_dir.exists():
        continue
    
    # Iterate through exam types
    for exam_type in ["Final", "Midterm 1", "Midterm 2"]:
        exam_dir = subject_dir / exam_type
        
        if not exam_dir.exists():
            continue
        
        # Look for target files
        for target_file in target_files:
            file_path = exam_dir / target_file
            
            if not file_path.exists():
                continue
            
            try:
                print(f"Processing: {file_path}")
                
                # Read the CSV file
                df = pd.read_csv(file_path, header=None)
                
                # Extract unix timestamp and sampling rate
                unix_timestamp = float(df.iloc[0, 0])
                sampling_rate = float(df.iloc[1, 0])
                
                # Skip first two rows and get data
                df_data = df.iloc[2:].reset_index(drop=True)
                
                # Convert to numeric, handling any non-numeric values
                df_data = df_data. apply(pd.to_numeric, errors='coerce')
                
                # Remove NaN values
                df_clean = df_data. dropna()
                
                if len(df_clean) == 0:
                    print(f"  Skipped: No valid data")
                    continue
                
                # Flatten all numeric data to a single series
                all_values = df_clean.values. flatten()
                all_values = all_values[~np.isnan(all_values)]
                
                if len(all_values) == 0:
                    print(f"  Skipped: No valid data after cleaning")
                    continue
                
                # Use robust active window detection v3 with pre-filtering
                start_sample, end_sample = robust_active_window_v3(
                    all_values,
                    prefilter_spikes=True,
                    end_trim_percentile=60,
                    min_activity_density=0.15
                )
                
                if start_sample is not None and end_sample is not None:
                    # Convert sample indices to milliseconds
                    start_ms = int((start_sample / sampling_rate) * 1000)
                    end_ms = int((end_sample / sampling_rate) * 1000)
                    
                    # Create file identifier without sensor descriptor
                    file_id = f"S{subject_num}_{exam_type}"
                    
                    results.append({
                        'file_name': file_id,
                        'beginning_ms': start_ms,
                        'end_ms': end_ms
                    })
                    
                    print(f"  Active window: {start_ms}ms - {end_ms}ms")
                else:
                    print(f"  Skipped: No active window detected")
                    
            except Exception as e:
                print(f"  Error processing {file_path}: {e}")

# Save results to CSV
if results:
    results_df = pd. DataFrame(results)
    output_file = current_dir / "active_windows.csv"
    results_df.to_csv(output_file, index=False)
    print(f"\nResults saved to {output_file}")
    print(f"Total windows found: {len(results)}")
else:
    print("\nNo active windows found!")