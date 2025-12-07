"""
Plot cropped_data vs filtered_data on the same graph for comparison.
Allows selecting a specific sensor, then cycles through all matching files.
Close each plot window to advance to the next one.
"""
import os
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np

# Get the current directory
current_dir = Path.cwd()
cropped_data_dir = current_dir / "cropped_data"
filtered_data_dir = current_dir / "filtered_data"

# User input
print("Available sensors: ACC, BVP, EDA, HR, TEMP")
target_sensor = input("Enter sensor to compare (e.g., EDA): ").strip()

# Find all matching files
cropped_files = sorted(cropped_data_dir.rglob(f"{target_sensor}.csv"))

if not cropped_files:
    print(f"No {target_sensor} files found in {cropped_data_dir}")
    exit(1)

print(f"Found {len(cropped_files)} matching files")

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
    
    return sig, fs

# Iterate through each matching file
for cropped_path in cropped_files:
    # Extract subject and exam type from path
    parts = cropped_path.parts
    subject = parts[-3]  # e.g., 'S1'
    exam_type = parts[-2]  # e.g., 'Final', 'Midterm 1', etc.
    
    filtered_path = filtered_data_dir / subject / exam_type / f"{target_sensor}.csv"
    
    if not filtered_path.exists():
        print(f"Skipping {subject}_{exam_type}: filtered file not found")
        continue
    
    try:
        print(f"\nPlotting: {subject}_{exam_type}_{target_sensor}")
        
        # Read both files
        cropped_sig, cropped_fs = read_signal_csv(cropped_path)
        filtered_sig, filtered_fs = read_signal_csv(filtered_path)
        
        # Create figure with subplots
        fig, axes = plt.subplots(3, 1, figsize=(14, 10))
        
        # Plot 1: Full comparison
        ax1 = axes[0]
        if cropped_sig.ndim == 1:
            ax1.plot(cropped_sig, label='Cropped (Original)', alpha=0.7, linewidth=0.8)
            ax1.plot(filtered_sig, label='Filtered', alpha=0.7, linewidth=0.8)
        else:
            # Multi-channel (ACC) - plot magnitude
            cropped_mag = np.linalg.norm(cropped_sig, axis=1)
            filtered_mag = np.linalg.norm(filtered_sig, axis=1)
            ax1.plot(cropped_mag, label='Cropped (Original)', alpha=0.7, linewidth=0.8)
            ax1.plot(filtered_mag, label='Filtered', alpha=0.7, linewidth=0.8)
        
        ax1.set_title(f'Full Signal Comparison: {subject}_{exam_type}_{target_sensor}')
        ax1.set_xlabel('Sample Index')
        ax1.set_ylabel('Signal Value')
        ax1.legend(loc='best')
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Zoomed in (first 1000 samples or 10% of signal)
        ax2 = axes[1]
        zoom_samples = min(1000, len(cropped_sig) // 10)
        if cropped_sig.ndim == 1:
            ax2.plot(cropped_sig[:zoom_samples], label='Cropped (Original)', alpha=0.7, linewidth=1.0)
            ax2.plot(filtered_sig[:zoom_samples], label='Filtered', alpha=0.7, linewidth=1.0)
        else:
            cropped_mag = np.linalg.norm(cropped_sig, axis=1)
            filtered_mag = np.linalg.norm(filtered_sig, axis=1)
            ax2.plot(cropped_mag[:zoom_samples], label='Cropped (Original)', alpha=0.7, linewidth=1.0)
            ax2.plot(filtered_mag[:zoom_samples], label='Filtered', alpha=0.7, linewidth=1.0)
        
        ax2.set_title(f'Zoomed View (First {zoom_samples} samples)')
        ax2.set_xlabel('Sample Index')
        ax2.set_ylabel('Signal Value')
        ax2.legend(loc='best')
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: Difference (what the filter removed)
        ax3 = axes[2]
        if cropped_sig.ndim == 1:
            difference = cropped_sig - filtered_sig
            ax3.plot(difference, label='Removed by Filter', color='red', alpha=0.7, linewidth=0.8)
        else:
            cropped_mag = np.linalg.norm(cropped_sig, axis=1)
            filtered_mag = np.linalg.norm(filtered_sig, axis=1)
            difference = cropped_mag - filtered_mag
            ax3.plot(difference, label='Removed by Filter (Magnitude)', color='red', alpha=0.7, linewidth=0.8)
        
        ax3.set_title('Difference: What the Filter Removed')
        ax3.set_xlabel('Sample Index')
        ax3.set_ylabel('Signal Difference')
        ax3.legend(loc='best')
        ax3.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()  # Blocks until window is closed
        
    except Exception as e:
        print(f"Error processing {cropped_path.name}: {e}")

print("\nDone! All comparison plots have been displayed.")
