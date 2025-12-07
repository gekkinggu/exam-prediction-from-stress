import pandas as pd
from pathlib import Path

# Configuration
results_dir = Path.cwd() / "analysis_results"

# Define key metric columns to display for each analysis focus
key_metrics = {
    "data_quality": ["subject", "exam", "sensor", "num_samples", "num_nans", "pct_dropouts"],
    "signal_characteristics": ["subject", "exam", "sensor", "mean", "std", "min", "max", "dominant_frequency", "spectral_entropy"],
    "spikes": ["subject", "exam", "sensor", "num_spikes", "spike_rate_per_min", "max_derivative"],
    "frequency_bands": ["subject", "exam", "sensor", "total_power"],
    "filter_recommendations": ["subject", "exam", "sensor", "recommended_hp", "recommended_lp"]
}

# Load all metrics
sensors = ["EDA", "BVP", "ACC", "HR", "TEMP"]
all_metrics = {}

for sensor in sensors:
    csv_file = results_dir / f"metrics_{sensor}.csv"
    if csv_file.exists():
        df = pd.read_csv(csv_file)
        all_metrics[sensor] = df
        print(f"Loaded {sensor}: {len(df)} rows, {len(df.columns)} columns")
    else:
        print(f"Warning: {csv_file} not found")

# Create readable summaries
output_dir = results_dir / "readable_summaries"
output_dir.mkdir(exist_ok=True)

# 1. Data Quality Report
print("\n=== DATA QUALITY REPORT ===")
quality_data = []
for sensor, df in all_metrics.items():
    if "pct_dropouts" in df.columns:
        cols_to_use = [c for c in key_metrics["data_quality"] if c in df.columns]
        df_quality = df[cols_to_use].sort_values("pct_dropouts", ascending=False)
        quality_data.append(df_quality)
        print(f"\n{sensor} - Top issues:")
        print(df_quality.head(3).to_string(index=False))

if quality_data:
    quality_combined = pd.concat(quality_data, ignore_index=True)
    quality_combined.to_csv(output_dir / "1_data_quality_report.csv", index=False)
    print(f"\nSaved to: 1_data_quality_report.csv")

# 2. Signal Characteristics Summary
print("\n=== SIGNAL CHARACTERISTICS ===")
char_data = []
for sensor, df in all_metrics.items():
    cols_to_use = [c for c in key_metrics["signal_characteristics"] if c in df.columns]
    df_char = df[cols_to_use]
    char_data.append(df_char)
    print(f"\n{sensor} - Mean values across all sessions:")
    for col in ["mean", "std", "dominant_frequency"]:
        if col in df.columns:
            print(f"  {col}: {df[col].mean():.2f}")

if char_data:
    char_combined = pd.concat(char_data, ignore_index=True)
    char_combined.to_csv(output_dir / "2_signal_characteristics.csv", index=False)
    print(f"\nSaved to: 2_signal_characteristics.csv")

# 3. Spike Analysis
print("\n=== SPIKE ANALYSIS ===")
spike_data = []
for sensor, df in all_metrics.items():
    if "num_spikes" in df.columns:
        cols_to_use = [c for c in key_metrics["spikes"] if c in df.columns]
        df_spikes = df[cols_to_use]
        df_spikes = df_spikes[df_spikes["num_spikes"] > 0].sort_values("num_spikes", ascending=False)
        spike_data.append(df_spikes)
        print(f"\n{sensor} - Sessions with most spikes:")
        print(df_spikes.head(3).to_string(index=False))

if spike_data:
    spike_combined = pd.concat(spike_data, ignore_index=True)
    spike_combined.to_csv(output_dir / "3_spike_analysis.csv", index=False)
    print(f"\nSaved to: 3_spike_analysis.csv")

# 4. Filter Recommendations
print("\n=== FILTER RECOMMENDATIONS ===")
filter_data = []
for sensor, df in all_metrics.items():
    if "recommended_hp" in df.columns and "recommended_lp" in df.columns:
        cols_to_use = [c for c in key_metrics["filter_recommendations"] if c in df.columns]
        df_filters = df[cols_to_use]
        filter_data.append(df_filters)
        print(f"\n{sensor} - Recommended filter ranges:")
        if "recommended_hp" in df.columns and "recommended_lp" in df.columns:
            hp_mean = df["recommended_hp"].mean()
            lp_mean = df["recommended_lp"].mean()
            print(f"  High-pass: {hp_mean:.4f} Hz (avg)")
            print(f"  Low-pass: {lp_mean:.2f} Hz (avg)")

if filter_data:
    filter_combined = pd.concat(filter_data, ignore_index=True)
    filter_combined.to_csv(output_dir / "4_filter_recommendations.csv", index=False)
    print(f"\nSaved to: 4_filter_recommendations.csv")

# 5. Per-Subject Summary
print("\n=== PER-SUBJECT SUMMARY ===")
try:
    summary_subject = pd.read_csv(results_dir / "summary_per_subject.csv")
    print(summary_subject.to_string(index=False))
    summary_subject.to_csv(output_dir / "5_summary_per_subject.csv", index=False)
except FileNotFoundError:
    print("summary_per_subject.csv not found")

# 6. Per-Exam Summary
print("\n=== PER-EXAM SUMMARY ===")
try:
    summary_exam = pd.read_csv(results_dir / "summary_per_exam.csv")
    print(summary_exam.to_string(index=False))
    summary_exam.to_csv(output_dir / "6_summary_per_exam.csv", index=False)
except FileNotFoundError:
    print("summary_per_exam.csv not found")

# 7. Problematic Sessions (high dropouts or errors)
print("\n=== PROBLEMATIC SESSIONS ===")
problematic = []
for sensor, df in all_metrics.items():
    if "error" in df.columns:
        df_errors = df[df["error"].notna()][["subject", "exam", "sensor", "error"]]
        problematic.append(df_errors)
    if "pct_dropouts" in df.columns:
        df_dropouts = df[df["pct_dropouts"] > 0.05][["subject", "exam", "sensor", "pct_dropouts"]]
        problematic.append(df_dropouts)

if problematic:
    problematic_combined = pd.concat(problematic, ignore_index=True).drop_duplicates()
    print(f"\nFound {len(problematic_combined)} problematic sessions")
    print(problematic_combined.to_string(index=False))
    problematic_combined.to_csv(output_dir / "7_problematic_sessions.csv", index=False)

print(f"\n\nAll readable summaries saved to: {output_dir}")