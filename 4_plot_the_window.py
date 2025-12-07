import os
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Get the current directory and raw_data folder path
current_dir = Path.cwd()
raw_data_dir = current_dir / "raw_data"

# Load active windows data
active_windows_path = current_dir / "active_windows.csv"
active_windows_df = pd.read_csv(active_windows_path)
print(f"Loaded {len(active_windows_df)} active window entries")

# Specify the CSV filename you want to search for (edit this line)
target_filename = "EDA.csv"  # Change this to the filename you want

# Find all CSV files matching the target filename in raw_data folder (including subfolders)
csv_files = list(raw_data_dir.rglob(target_filename))

if not csv_files:
    print(f"No CSV files found in {raw_data_dir}")
else:
    print(f"Found {len(csv_files)} CSV file(s)")
    
    # Iterate through each CSV file
    for csv_file in csv_files:
        try:
            print(f"\nPlotting: {csv_file.name}")
            
            # Extract metadata from path
            parts = csv_file.parts
            subject = parts[-3]      # "S1", "S2", etc.
            exam_type = parts[-2]    # "Final", "Midterm 1", "Midterm 2"
            sensor = csv_file.stem   # "ACC", "BVP", etc.
            file_id = f"{subject}_{exam_type}_{sensor}"
            window_id = f"{subject}_{exam_type}"  # New format for active_windows lookup
            print(f"File ID: {file_id} (Window ID: {window_id})")
            
            # Read the CSV file (following the universal pattern)
            df_raw = pd.read_csv(csv_file, header=None)
            unix_timestamp = float(df_raw.iloc[0, 0])
            sampling_rate = float(df_raw.iloc[1, 0])
            df_data = df_raw.iloc[2:]  # Skip first two metadata rows
            
            # Convert to numeric
            df_data = df_data.apply(pd.to_numeric, errors='coerce')
            
            # Calculate time in milliseconds
            time_ms = (df_data.index / sampling_rate) * 1000
            
            # Create a new figure
            plt.figure(figsize=(12, 6))
            
            # Plot all numeric columns as line graphs without markers
            for column in df_data.select_dtypes(include=['number']).columns:
                plt.plot(time_ms, df_data[column], label=f"Column {column}")
            
            # Anchor active window to the subject-exam entry (new format)
            window_match = active_windows_df[active_windows_df['file_name'] == window_id]
            if not window_match.empty:
                beginning_ms = window_match.iloc[0]['beginning_ms']
                end_ms = window_match.iloc[0]['end_ms']
                
                # Draw vertical lines at beginning and end of active window
                plt.axvline(x=beginning_ms, color='green', linestyle='--', linewidth=2, label=f'Start: {beginning_ms} ms')
                plt.axvline(x=end_ms, color='red', linestyle='--', linewidth=2, label=f'End: {end_ms} ms')
                print(f"Drew active window lines for {window_id}: {beginning_ms} ms to {end_ms} ms")
            else:
                print(f"Warning: No active window data found for {window_id}")
            
            plt.title(f"{file_id} (Sampling Rate: {sampling_rate} Hz)")
            plt.xlabel("Time (milliseconds)")
            plt.ylabel("Values")
            plt.legend()
            plt.grid(True)
            
            # Display the plot (blocking - closes when window is closed)
            plt.show()
            
        except Exception as e:
            print(f"Error processing {csv_file.name}: {e}")

print("\nDone! All CSV files have been plotted.")