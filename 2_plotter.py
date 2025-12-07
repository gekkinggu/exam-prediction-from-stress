import os
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Get the current directory and raw_data folder path
current_dir = Path.cwd()
raw_data_dir = current_dir / "filtered_data"

# Specify the CSV filename you want to search for (edit this line)
target_filename = "EDA.csv"

# Find all CSV files matching the target filename in raw_data folder (including subfolders)
csv_files = list(raw_data_dir.rglob(target_filename))

if not csv_files:
    print(f"No CSV files found in {raw_data_dir}")
else:
    print(f"Found {len(csv_files)} CSV file(s)")
    
    # Iterate through each CSV file
    for csv_file in csv_files:
        try:
            # Extract subject and exam type from path
            parts = csv_file.parts
            subject = parts[-3]  # e.g., 'S1'
            exam_type = parts[-2]  # e.g., 'Final', 'Midterm 1', etc.
            sensor = csv_file.stem  # e.g., 'EDA'
            
            print(f"\nPlotting: {subject}_{exam_type}_{sensor}")
            
            # Read the CSV file following the data structure convention
            df = pd.read_csv(csv_file, header=None)
            unix_timestamp = float(df.iloc[0, 0])
            sampling_rate = float(df.iloc[1, 0])
            df_data = df.iloc[2:]  # Skip first two metadata rows
            
            # Reset index for plotting
            df_data = df_data.reset_index(drop=True)
            
            # Create a new figure
            plt.figure(figsize=(12, 6))
            
            # Plot all columns as line graphs
            for column in df_data.columns:
                plt.plot(df_data.index, df_data[column], label=f"Channel {column}", linewidth=0.5)
            
            plt.title(f"{subject}_{exam_type}_{sensor} (Sampling Rate: {sampling_rate} Hz)")
            plt.xlabel("Sample Index")
            plt.ylabel("Sensor Value")
            plt.legend(loc='best', fontsize=8)
            plt.grid(True, alpha=0.3)
            
            # Display the plot (blocking - closes when window is closed)
            plt.show()
            
        except Exception as e:
            print(f"Error processing {csv_file.name}: {e}")

print("\nDone! All CSV files have been plotted.")