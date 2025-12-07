"""
Extract sliding-window features (30s window, 50% overlap) from normalized_data.
Outputs three CSVs under analysis_results/extracted_features:
- features_midterm1.csv
- features_midterm2.csv
- features_final.csv

Window IDs reset per subject/exam: S{n}_{k}.
Only full windows kept (partial tails dropped).
"""
import os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import signal, stats

BASE_DIR = Path(__file__).resolve().parent
NORMALIZED_DIR = BASE_DIR / "normalized_data"
OUTPUT_DIR = BASE_DIR / "extracted_features"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

WINDOW_SEC = 30.0
OVERLAP = 0.5  # 50%

EXAMS = ["Midterm 1", "Midterm 2", "Final"]
SENSORS = ["EDA", "BVP", "ACC", "HR", "TEMP"]

# ---------- Utility reading/writing ----------

def read_signal_csv(path: Path):
    """Read CSV with two metadata rows (timestamp, fs). Returns sig (np.ndarray), fs (float)."""
    with open(path, "r") as f:
        lines = f.readlines()
    if len(lines) < 3:
        raise ValueError(f"File {path} has less than 3 rows.")
    fs = float(lines[1].strip().split(',')[0])
    data = []
    for line in lines[2:]:
        line = line.strip()
        if not line:
            continue
        vals = [float(v.strip()) for v in line.split(',')]
        data.append(vals)
    if not data:
        raise ValueError(f"No data found in {path}")
    arr = np.array(data, dtype=float)
    if arr.ndim == 2 and arr.shape[1] == 1:
        arr = arr[:, 0]
    return arr, fs

# ---------- Windowing ----------

def iter_windows(sig: np.ndarray, fs: float, win_sec: float, overlap: float):
    win = int(fs * win_sec)
    if win <= 0:
        return
    hop = max(1, int(win * (1 - overlap)))
    n = len(sig)
    start = 0
    while start + win <= n:
        end = start + win
        yield start, end, sig[start:end]
        start += hop

# ---------- Feature helpers ----------

def spectral_entropy(sig: np.ndarray, fs: float):
    f, pxx = signal.welch(sig, fs=fs, nperseg=min(len(sig), 256))
    if pxx.sum() <= 0:
        return np.nan
    p = pxx / pxx.sum()
    return stats.entropy(p)

def spectral_centroid(sig: np.ndarray, fs: float):
    f, pxx = signal.welch(sig, fs=fs, nperseg=min(len(sig), 256))
    if pxx.sum() <= 0:
        return np.nan
    return np.sum(f * pxx) / np.sum(pxx)

def band_power(sig: np.ndarray, fs: float, band):
    f, pxx = signal.welch(sig, fs=fs, nperseg=min(len(sig), 256))
    mask = (f >= band[0]) & (f <= band[1])
    return np.trapezoid(pxx[mask], f[mask]) if np.any(mask) else 0.0

def linear_slope(sig: np.ndarray):
    x = np.arange(len(sig))
    res = stats.linregress(x, sig)
    return res.slope

def zero_crossings(sig: np.ndarray):
    sig = np.asarray(sig)
    return int(np.sum(np.diff(np.sign(sig)) != 0))

# ---------- EDA features ----------

def eda_features(win: np.ndarray, fs: float):
    feats = {}
    feats["eda_mean"] = np.mean(win)
    feats["eda_median"] = np.median(win)
    feats["eda_std"] = np.std(win)
    feats["eda_min"] = np.min(win)
    feats["eda_max"] = np.max(win)
    feats["eda_range"] = feats["eda_max"] - feats["eda_min"]
    feats["eda_slope"] = linear_slope(win)
    # Derivatives
    d1 = np.diff(win)
    d2 = np.diff(win, n=2)
    feats["eda_first_derivative_mean"] = np.mean(d1) if len(d1) else np.nan
    feats["eda_second_derivative_mean"] = np.mean(d2) if len(d2) else np.nan
    # SCR peaks (simple peak detection)
    prominence = 0.02  # sensible default in microSiemens
    height = feats["eda_min"] + 0.01
    distance = max(1, int(fs * 1.0))  # at least 1s apart
    peaks, props = signal.find_peaks(win, prominence=prominence, height=height, distance=distance)
    feats["eda_num_scr_peaks"] = len(peaks)
    if len(peaks) > 0:
        amps = win[peaks]
        feats["eda_mean_scr_amplitude"] = float(np.mean(amps))
        feats["eda_max_scr_amplitude"] = float(np.max(amps))
        widths = signal.peak_widths(win, peaks, rel_height=0.5)
        # rise time approximated by left_ips to peak
        rise_times = (peaks - widths[2]) / fs
        recovery_times = (widths[3] - peaks) / fs
        feats["eda_scr_rise_time"] = float(np.mean(rise_times)) if len(rise_times) else np.nan
        feats["eda_scr_recovery_time"] = float(np.mean(recovery_times)) if len(recovery_times) else np.nan
    else:
        feats["eda_mean_scr_amplitude"] = np.nan
        feats["eda_max_scr_amplitude"] = np.nan
        feats["eda_scr_rise_time"] = np.nan
        feats["eda_scr_recovery_time"] = np.nan
    # Frequency domain
    feats["eda_power_lowfreq"] = band_power(win, fs, (0.0, 0.1))
    feats["eda_power_highfreq"] = band_power(win, fs, (0.1, 0.5))
    feats["eda_spectral_centroid"] = spectral_centroid(win, fs)
    feats["eda_spectral_entropy"] = spectral_entropy(win, fs)
    return feats

# ---------- BVP / HRV helpers ----------

def bvp_peak_features(win: np.ndarray, fs: float):
    feats = {}
    distance = max(1, int(fs * 0.3))  # min 0.3s between beats (~200 bpm)
    peaks, props = signal.find_peaks(win, prominence=0.05, distance=distance)
    if len(peaks) < 2:
        feats.update({
            "hr_mean": np.nan, "hr_std": np.nan,
            "bvp_pulse_amplitude_mean": np.nan, "bvp_pulse_amplitude_std": np.nan,
            "bvp_rise_time_mean": np.nan, "bvp_pulse_width_mean": np.nan,
            "bvp_pulse_area_mean": np.nan, "bvp_systolic_peak_height_mean": np.nan,
            "bvp_dicrotic_notch_prominence": np.nan,
            "bvp_entropy": np.nan
        })
        return feats
    ibi = np.diff(peaks) / fs  # seconds
    hr = 60.0 / ibi
    feats["hr_mean"] = float(np.mean(hr))
    feats["hr_std"] = float(np.std(hr))
    # Pulse morphology
    amps = win[peaks]
    feats["bvp_pulse_amplitude_mean"] = float(np.mean(amps))
    feats["bvp_pulse_amplitude_std"] = float(np.std(amps))
    widths = signal.peak_widths(win, peaks, rel_height=0.5)
    feats["bvp_pulse_width_mean"] = float(np.mean(widths[0] / fs)) if len(widths[0]) else np.nan
    feats["bvp_rise_time_mean"] = float(np.mean((peaks - widths[2]) / fs)) if len(widths[2]) else np.nan
    feats["bvp_systolic_peak_height_mean"] = float(np.mean(amps))
    # Area per beat (approx integrate between half-height points)
    areas = []
    for li, ri in zip(widths[2], widths[3]):
        l = int(max(0, np.floor(li)))
        r = int(min(len(win)-1, np.ceil(ri)))
        if r > l:
            areas.append(np.trapezoid(win[l:r], dx=1/fs))
    feats["bvp_pulse_area_mean"] = float(np.mean(areas)) if areas else np.nan
    # Dicrotic notch prominence: difference between systolic peak and minimum in following 0.4s
    notch_prom = []
    max_gap = int(fs * 0.4)
    for p in peaks:
        r = min(len(win), p + max_gap)
        if r > p:
            notch_prom.append(win[p] - np.min(win[p:r]))
    feats["bvp_dicrotic_notch_prominence"] = float(np.mean(notch_prom)) if notch_prom else np.nan
    # Entropy of pulse amplitudes
    if len(amps) > 0:
        hist, _ = np.histogram(amps, bins='auto', density=True)
        hist = hist[hist > 0]
        feats["bvp_entropy"] = float(stats.entropy(hist)) if hist.size > 0 else np.nan
    else:
        feats["bvp_entropy"] = np.nan
    return feats

# ---------- ACC features ----------

def acc_features(win: np.ndarray, fs: float):
    feats = {}
    if win.ndim == 1:
        win = win.reshape(-1, 1)
    axes = ['x', 'y', 'z']
    for i in range(min(3, win.shape[1])):
        x = win[:, i]
        feats[f"acc_{axes[i]}_mean"] = float(np.mean(x))
        feats[f"acc_{axes[i]}_std"] = float(np.std(x))
        feats[f"acc_{axes[i]}_energy"] = float(np.sum(x**2) / len(x))
        # Entropy via histogram
        hist, _ = np.histogram(x, bins='auto', density=True)
        hist = hist[hist > 0]
        feats[f"acc_{axes[i]}_entropy"] = float(stats.entropy(hist)) if hist.size > 0 else np.nan
        feats[f"acc_{axes[i]}_zero_crossings"] = zero_crossings(x)
    # Magnitude
    mag = np.linalg.norm(win[:, :min(3, win.shape[1])], axis=1)
    feats["acc_magnitude_mean"] = float(np.mean(mag))
    feats["acc_magnitude_std"] = float(np.std(mag))
    feats["acc_magnitude_energy"] = float(np.sum(mag**2) / len(mag))
    # Correlations
    if win.shape[1] >= 2:
        feats["acc_corr_xy"] = float(np.corrcoef(win[:,0], win[:,1])[0,1]) if np.std(win[:,0])>0 and np.std(win[:,1])>0 else np.nan
    else:
        feats["acc_corr_xy"] = np.nan
    if win.shape[1] >= 3:
        feats["acc_corr_xz"] = float(np.corrcoef(win[:,0], win[:,2])[0,1]) if np.std(win[:,0])>0 and np.std(win[:,2])>0 else np.nan
        feats["acc_corr_yz"] = float(np.corrcoef(win[:,1], win[:,2])[0,1]) if np.std(win[:,1])>0 and np.std(win[:,2])>0 else np.nan
    else:
        feats["acc_corr_xz"] = np.nan
        feats["acc_corr_yz"] = np.nan
    return feats

# ---------- HR features ----------

def hr_features(win: np.ndarray, fs: float):
    feats = {}
    feats["hr_mean"] = float(np.mean(win))
    feats["hr_std"] = float(np.std(win))
    feats["hr_slope"] = linear_slope(win)
    # Entropy via histogram
    hist, _ = np.histogram(win, bins='auto', density=True)
    hist = hist[hist > 0]
    feats["hr_entropy"] = float(stats.entropy(hist)) if hist.size > 0 else np.nan
    feats["hr_delta"] = float(win[-1] - win[0]) if len(win) > 1 else 0.0
    return feats

# ---------- TEMP features ----------

def temp_features(win: np.ndarray, fs: float):
    feats = {}
    feats["temp_mean"] = float(np.mean(win))
    feats["temp_std"] = float(np.std(win))
    feats["temp_min"] = float(np.min(win))
    feats["temp_max"] = float(np.max(win))
    feats["temp_range"] = feats["temp_max"] - feats["temp_min"]
    feats["temp_slope"] = linear_slope(win)
    roc = np.abs(np.diff(win))
    feats["temp_rate_of_change_mean"] = float(np.mean(roc)) if len(roc) else np.nan
    feats["temp_spectral_entropy"] = spectral_entropy(win, fs)
    return feats

# ---------- Main extraction ----------

def process_sensor_window(sensor: str, win: np.ndarray, fs: float):
    if sensor == "EDA":
        return eda_features(win, fs)
    if sensor == "BVP":
        return bvp_peak_features(win, fs)
    if sensor == "ACC":
        return acc_features(win, fs)
    if sensor == "HR":
        return hr_features(win, fs)
    if sensor == "TEMP":
        return temp_features(win, fs)
    return {}


def collect_features():
    results = {exam: {sensor: [] for sensor in SENSORS} for exam in EXAMS}
    for subj_dir in sorted(NORMALIZED_DIR.glob("S*")):
        if not subj_dir.is_dir():
            continue
        subj = subj_dir.name
        print(f"Subject {subj}...")
        for exam in EXAMS:
            exam_dir = subj_dir / exam
            if not exam_dir.exists():
                print(f"  {exam}: missing directory, skipping")
                continue
            print(f"  {exam}: scanning sensors")
            for sensor in SENSORS:
                window_counter = 1
                fpath = exam_dir / f"{sensor}.csv"
                if not fpath.exists():
                    print(f"    {sensor}: file not found, skipping")
                    continue
                try:
                    sig, fs = read_signal_csv(fpath)
                except Exception as e:
                    print(f"Skip {subj} {exam} {sensor}: {e}")
                    continue
                win_samples = int(fs * WINDOW_SEC)
                if len(sig) < win_samples:
                    print(f"    {sensor}: not enough data for one window (len={len(sig)}, need={win_samples})")
                    continue
                local_windows = 0
                for start, end, w in iter_windows(sig, fs, WINDOW_SEC, OVERLAP):
                    feats = process_sensor_window(sensor, w, fs)
                    row = {
                        "window_id": f"{subj}_{window_counter}",
                        "subject": subj,
                        "exam": exam,
                        "start_sec": start / fs,
                        "end_sec": end / fs,
                    }
                    row.update(feats)
                    results[exam][sensor].append(row)
                    window_counter += 1
                    local_windows += 1
                print(f"    {sensor}: windows added {local_windows}, window_counter now {window_counter-1}")
    return results


def save_outputs(results):
    for exam, sensor_data in results.items():
        exam_dir = OUTPUT_DIR / exam
        exam_dir.mkdir(parents=True, exist_ok=True)
        for sensor, rows in sensor_data.items():
            if not rows:
                continue
            df = pd.DataFrame(rows)
            out_path = exam_dir / f"{sensor}.csv"
            df.to_csv(out_path, index=False)
            print(f"Saved {exam}/{sensor}: {len(df)} rows -> {out_path}")


def main():
    results = collect_features()
    save_outputs(results)


if __name__ == "__main__":
    main()
