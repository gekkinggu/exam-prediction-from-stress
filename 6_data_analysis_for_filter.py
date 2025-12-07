"""
Analyze all sensor data from cropped_data directory and produce QA metrics.

This script walks the directory structure:
cropped_data/
    S1/
       Midterm 1/
          EDA.csv, BVP.csv, ACC.csv, HR.csv, TEMP.csv
       Midterm 2/
       Final/

Assumptions about CSV files:
- Every CSV contains one column (the signal) except ACC.csv which has three columns (x,y,z).
- The first row is a unix timestamp (single value or repeated) -- skip it.
- The second row is the sampling rate (Hz) -- read and use it then skip it.
- The remaining rows are numeric signal samples.

Outputs (saved in analysis_results/):
- metrics_EDA.csv, metrics_BVP.csv, metrics_ACC.csv, metrics_HR.csv, metrics_TEMP.csv
  Each file contains one row per session (Subject x Exam) and many columns of metrics.
- summary_per_subject.csv
- summary_per_exam.csv
- cluster_analysis_results.csv
"""
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import signal, stats
from scipy.signal import welch
from scipy.integrate import trapezoid
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt

def read_signal_csv(path):
    """
    Read CSV while skipping the first two rows.
    Return (signals, fs) where signals is a 1D numpy array or 2D for ACC (N x channels).
    """
    # Read raw lines first to handle metadata
    with open(path, 'r') as f:
        lines = f.readlines()
    
    if len(lines) < 3:
        raise ValueError(f"File {path} has less than 3 rows.")
    
    # Parse first two rows manually
    unix_timestamp = float(lines[0].strip().split(',')[0])
    fs_vals = lines[1].strip().split(',')
    fs = float(fs_vals[0])
    
    # Parse data rows - handle both comma-separated and regular CSV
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

def basic_time_stats(x):
    x = np.asarray(x)
    return {
        "mean": np.nanmean(x),
        "median": np.nanmedian(x),
        "std": np.nanstd(x),
        "var": np.nanvar(x),
        "min": np.nanmin(x),
        "max": np.nanmax(x),
        "range": np.nanmax(x) - np.nanmin(x),
        "iqr": stats.iqr(x, nan_policy='omit'),
        "skew": stats.skew(x, nan_policy='omit'),
        "kurtosis": stats.kurtosis(x, nan_policy='omit')
    }

def signal_integrity_metrics(x, fs, zero_threshold=1e-3):
    # dropouts: values near zero or exact zero (threshold)
    x = np.asarray(x)
    n = len(x)
    num_nans = int(np.sum(np.isnan(x)))
    num_dropouts = int(np.sum(np.abs(x) <= zero_threshold))
    pct_dropouts = 100.0 * num_dropouts / n
    # saturations near max and min
    maxv = np.nanmax(x)
    minv = np.nanmin(x)
    num_saturation_max = int(np.sum(np.isclose(x, maxv)))
    num_saturation_min = int(np.sum(np.isclose(x, minv)))
    pct_saturation = 100.0 * (num_saturation_max + num_saturation_min) / n
    return {
        "num_samples": n,
        "num_nans": num_nans,
        "num_dropouts": num_dropouts,
        "pct_dropouts": pct_dropouts,
        "num_saturation_max": num_saturation_max,
        "num_saturation_min": num_saturation_min,
        "pct_saturation": pct_saturation
    }

def spike_metrics(x):
    x = np.asarray(x)
    d = np.abs(np.diff(x))
    if len(d)==0:
        return {"num_spikes": 0, "spike_rate_per_min": 0, "max_derivative": 0, "std_derivative": 0}
    med = np.median(d[~np.isnan(d)])
    # avoid med=0
    med = max(med, 1e-12)
    thr = 5.0 * med
    spikes = np.sum(d > thr)
    # spike rate will be computed by the calling function using fs
    return {"num_spikes": int(spikes), "max_derivative": float(np.nanmax(d)), "std_derivative": float(np.nanstd(d)), "median_derivative": float(med)}

def compute_psd_metrics(x, fs, nperseg=None):
    x = np.asarray(x)
    # remove mean for PSD
    if np.all(np.isfinite(x)) and np.nanstd(x) > 0:
        f, pxx = welch(x - np.nanmean(x), fs=fs, nperseg=nperseg or min(1024, max(256, len(x)//8)))
    else:
        f = np.array([0.0])
        pxx = np.array([0.0])
    total_power = trapezoid(pxx, f) + 1e-20
    cumsum = np.cumsum(pxx) * np.mean(np.diff(f))
    # find frequency where cumulative energy reaches thresholds
    def freq_at_pct(pct):
        target = pct * total_power
        idx = np.searchsorted(cumsum, target)
        if idx >= len(f):
            return float(f[-1])
        return float(f[idx])
    dom_idx = np.argmax(pxx) if pxx.size>0 else 0
    dominant_frequency = float(f[dom_idx]) if f.size>0 else 0.0
    spectral_entropy = stats.entropy(pxx + 1e-20)
    return {
        "psd_freqs": f,
        "psd_vals": pxx,
        "dominant_frequency": dominant_frequency,
        "energy_90_freq": freq_at_pct(0.90),
        "energy_95_freq": freq_at_pct(0.95),
        "energy_99_freq": freq_at_pct(0.99),
        "total_power": total_power,
        "spectral_entropy": spectral_entropy
    }

def band_energy_fraction(f, pxx, band):
    # band is (f_low, f_high)
    f = np.asarray(f)
    pxx = np.asarray(pxx)
    mask = (f >= band[0]) & (f <= band[1])
    if np.sum(pxx) == 0:
        return 0.0
    band_power = trapezoid(pxx[mask], f[mask]) if np.any(mask) else 0.0
    total_power = trapezoid(pxx, f) + 1e-20
    return 100.0 * band_power / total_power

def analyze_signal_single(sig, fs, sensor_type):
    # sig can be 1D or 2D (for ACC)
    results = {}
    # handle ACC specially: compute magnitude plus per axis metrics
    if sensor_type == "ACC" and sig.ndim == 2 and sig.shape[1] >= 3:
        # per-axis
        axes = ['x','y','z']
        for i,ax in enumerate(axes):
            x = sig[:, i]
            ts = basic_time_stats(x)
            integrity = signal_integrity_metrics(x, fs)
            spikes = spike_metrics(x)
            psd = compute_psd_metrics(x, fs)
            results.update({ f"{ax}_{k}": v for k,v in ts.items() })
            results.update({ f"{ax}_{k}": v for k,v in integrity.items() })
            results.update({ f"{ax}_{k}": v for k,v in spikes.items() })
            results.update({ f"{ax}_{k}": v for k,v in psd.items() if isinstance(v,(int,float)) })
        # magnitude
        mag = np.linalg.norm(sig[:, :3], axis=1)
        ts = basic_time_stats(mag)
        integrity = signal_integrity_metrics(mag, fs)
        spikes = spike_metrics(mag)
        psd = compute_psd_metrics(mag, fs)
        results.update({ f"mag_{k}": v for k,v in ts.items() })
        results.update({ f"mag_{k}": v for k,v in integrity.items() })
        results.update({ f"mag_{k}": v for k,v in spikes.items() })
        results.update({ f"mag_{k}": v for k,v in psd.items() if isinstance(v,(int,float)) })
        # Store magnitude PSD arrays for plotting
        results['_psd_freqs'] = psd.get('psd_freqs', np.array([]))
        results['_psd_vals'] = psd.get('psd_vals', np.array([]))
        # compute band energy fractions for typical ACC bands
        f = psd['psd_freqs']; pxx = psd['psd_vals']
        results['acc_mag_band_0.3_3Hz_pct'] = band_energy_fraction(f, pxx, (0.3, 3.0))
        results['acc_mag_hf_above_10Hz_pct'] = band_energy_fraction(f, pxx, (10.0, f.max() if f.size>0 else 10.0))
        return results

    # for 1D signals
    x = np.asarray(sig).flatten()
    ts = basic_time_stats(x)
    integrity = signal_integrity_metrics(x, fs)
    spikes = spike_metrics(x)
    psd = compute_psd_metrics(x, fs)
    results.update(ts)
    results.update(integrity)
    results.update(spikes)
    # spike rate per minute (if samples available)
    if integrity['num_samples'] > 0:
        results['spike_rate_per_min'] = (spikes.get('num_spikes',0) / (integrity['num_samples'] / fs)) * 60.0
    # Store PSD arrays BEFORE filtering to numeric only
    psd_freqs_out = psd.get('psd_freqs', np.array([]))
    psd_vals_out = psd.get('psd_vals', np.array([]))
    results.update({ k:v for k,v in psd.items() if isinstance(v,(int,float)) })
    # band energy fractions based on sensor type
    f = psd['psd_freqs']; pxx = psd['psd_vals']
    if sensor_type == "EDA":
        results['eda_tonic_0_0.04_pct'] = band_energy_fraction(f, pxx, (0.0, 0.04))
        results['eda_scr_0.045_0.25_pct'] = band_energy_fraction(f, pxx, (0.045, 0.25))
        results['eda_hf_above_0.5_pct'] = band_energy_fraction(f, pxx, (0.5, f.max() if f.size>0 else 0.5))
    elif sensor_type == "BVP":
        results['bvp_cardiac_0.5_5Hz_pct'] = band_energy_fraction(f, pxx, (0.5, 5.0))
        results['bvp_hf_above_10Hz_pct'] = band_energy_fraction(f, pxx, (10.0, f.max() if f.size>0 else 10.0))
    elif sensor_type == "TEMP":
        results['temp_drift_0_0.01_pct'] = band_energy_fraction(f, pxx, (0.0, 0.01))
        results['temp_hf_above_0.5_pct'] = band_energy_fraction(f, pxx, (0.5, f.max() if f.size>0 else 0.5))
    elif sensor_type == "HR":
        results['hr_variability'] = np.nanstd(x)
    # recommended filter rules (conservative)
    # default recommendations
    rec_hp = 0.01
    rec_lp = min(1.0, max(0.5, psd['energy_95_freq']*1.2 if 'energy_95_freq' in psd else 0.5))
    # tweak for EDA
    if sensor_type == "EDA":
        # If 95% energy below 0.4 Hz -> lp 0.5 Hz good, else base on PSD
        if psd['energy_95_freq'] <= 0.4:
            rec_lp = 0.5
        else:
            rec_lp = min(1.0, max(0.5, psd['energy_95_freq']*1.1))
        # hp if a lot of very low frequency energy (tonic)
        if band_energy_fraction(f, pxx, (0.0, 0.02)) > 30.0:
            rec_hp = 0.02
    results['recommended_hp'] = rec_hp
    results['recommended_lp'] = rec_lp
    # Store PSD arrays for plotting (not filtered to numeric)
    results['_psd_freqs'] = psd_freqs_out
    results['_psd_vals'] = psd_vals_out
    return results

def collect_all_sessions(root):
    # walk subjects S1..S10 and exams
    root = Path(root)
    sessions = []
    for subj in sorted([p for p in root.iterdir() if p.is_dir()]):
        subj_name = subj.name
        for exam in sorted([q for q in subj.iterdir() if q.is_dir()]):
            exam_name = exam.name
            sessions.append({"subject": subj_name, "exam": exam_name, "path": exam})
    return sessions

def analyze_all(root, outdir):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    psd_dir = outdir / "psd_plots"
    psd_dir.mkdir(exist_ok=True)
    sessions = collect_all_sessions(root)
    sensors = ['EDA','BVP','ACC','HR','TEMP']
    results = {s: [] for s in sensors}
    psd_data = {s: [] for s in sensors}  # Store PSD data for plotting
    summary_subject = {}
    summary_exam = {}
    for ses in sessions:
        subj = ses['subject']; exam = ses['exam']; base = ses['path']
        for sensor in sensors:
            fname = base / f"{sensor}.csv"
            row = {"subject": subj, "exam": exam, "sensor": sensor}
            if not fname.exists():
                row.update({"error":"missing"})
                results[sensor].append(row)
                continue
            try:
                sig, fs = read_signal_csv(fname)
            except Exception as e:
                row.update({"error": f"read_error: {e}"})
                results[sensor].append(row)
                continue
            # analyze
            try:
                metrics = analyze_signal_single(sig, fs, sensor)
            except Exception as e:
                row.update({"error": f"analyze_error: {e}"})
                results[sensor].append(row)
                continue
            row.update({"fs": fs})
            # Debug: print what's in metrics
            psd_keys = [k for k in metrics.keys() if 'psd' in k.lower()]
            if psd_keys:
                print(f"Found PSD keys in {sensor} metrics: {psd_keys}")
            row.update(metrics)
            results[sensor].append(row)
            # Store PSD data for plotting - extract from metrics dict BEFORE updating row
            try:
                if '_psd_freqs' in metrics and '_psd_vals' in metrics:
                    f = metrics['_psd_freqs']
                    pxx = metrics['_psd_vals']
                    if isinstance(f, np.ndarray) and isinstance(pxx, np.ndarray):
                        psd_data[sensor].append({
                            "subject": subj,
                            "exam": exam,
                            "psd_freqs": f.copy(),
                            "psd_vals": pxx.copy()
                        })
                        print(f"  Stored PSD for {subj}_{exam}_{sensor}: {len(f)} freq points")
            except Exception as e:
                print(f"  Error storing PSD for {subj}_{exam}_{sensor}: {e}")
    # convert each sensor result to dataframe and save
    saved_files = []
    for sensor in sensors:
        df = pd.DataFrame(results[sensor])
        outpath = outdir / f"metrics_{sensor}.csv"
        df.to_csv(outpath, index=False)
        saved_files.append(str(outpath))
    
    # Plot PSDs - collect directly from metrics without numpy array fields
    for sensor in sensors:
        print(f"Processing PSD plots for {sensor}: {len(psd_data[sensor])} entries")
        if psd_data[sensor]:
            fig, ax = plt.subplots(figsize=(12, 6))
            plot_count = 0
            for psd_entry in psd_data[sensor]:
                f = psd_entry['psd_freqs']
                pxx = psd_entry['psd_vals']
                if isinstance(f, np.ndarray) and isinstance(pxx, np.ndarray) and len(f) > 0 and len(pxx) > 0:
                    label = f"{psd_entry['subject']}_{psd_entry['exam']}"
                    ax.semilogy(f, pxx, alpha=0.5, label=label)
                    plot_count += 1
            
            print(f"  Plotted {plot_count} curves")
            if plot_count > 0:
                ax.set_xlabel('Frequency (Hz)')
                ax.set_ylabel('Power Spectral Density')
                ax.set_title(f'PSD Comparison - {sensor}')
                ax.legend(fontsize=8, loc='best')
                ax.grid(True, alpha=0.3)
                plot_path = psd_dir / f"psd_{sensor}.png"
                plt.savefig(plot_path, dpi=100, bbox_inches='tight')
                print(f"  Saved: {plot_path}")
                saved_files.append(str(plot_path))
            plt.close(fig)
    # create subject and exam summaries
    combined = []
    for s in sensors:
        try:
            df = pd.read_csv(outdir / f"metrics_{s}.csv")
            df['sensor'] = s
            combined.append(df)
        except:
            continue
    if combined:
        big = pd.concat(combined, sort=False, ignore_index=True)
        # summary per subject
        summary_s = big.groupby('subject').agg({
            'sensor':'count',
            'pct_dropouts':'mean',
            'mean':'mean',
            'std':'mean'
        }).rename(columns={'sensor':'num_records'}).reset_index()
        summary_s.to_csv(outdir / "summary_per_subject.csv", index=False)
        # summary per exam
        summary_e = big.groupby('exam').agg({
            'sensor':'count',
            'pct_dropouts':'mean',
            'mean':'mean',
            'std':'mean'
        }).rename(columns={'sensor':'num_records'}).reset_index()
        summary_e.to_csv(outdir / "summary_per_exam.csv", index=False)
        # clustering on a subset of numeric metrics for sessions
        numeric_cols = ['pct_dropouts','std','dominant_frequency','energy_95_freq']
        # filter rows that have these columns
        cluster_df = big[[c for c in ['subject','exam','sensor'] + numeric_cols if c in big.columns]].dropna()
        if len(cluster_df) >= 4:
            X = cluster_df[numeric_cols].values
            scaler = StandardScaler()
            Xs = scaler.fit_transform(X)
            kmeans = KMeans(n_clusters=4, random_state=0).fit(Xs)
            cluster_df['cluster'] = kmeans.labels_
            cluster_df.to_csv(outdir / "cluster_analysis_results.csv", index=False)
        else:
            # still save empty cluster file with what we have
            cluster_df.to_csv(outdir / "cluster_analysis_results.csv", index=False)
    print(f"Saved metric CSVs: {saved_files}")
    print(f"Saved summary files to {outdir}")

if __name__ == '__main__':
    root = r'c:\Users\rivaa\Documents\_MEDICAL TECHNOLOGY\Semester 5\ML bang-bang\FINAL PROJECT\cropped_data'
    outdir = r'c:\Users\rivaa\Documents\_MEDICAL TECHNOLOGY\Semester 5\ML bang-bang\FINAL PROJECT\analysis_results'
    analyze_all(root, outdir)
