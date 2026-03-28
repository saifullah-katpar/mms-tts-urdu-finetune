"""
Dataset Quality Evaluation & Cleaning Pipeline.

Applies the following checks to each clip:
  1. SNR estimation — discard below threshold
  2. Clipping/saturation detection — flag peaks at ±1.0
  3. Loudness measurement (LUFS) — report deviation from -23 LUFS
  4. Background noise reduction (noisereduce)
  5. Loudness normalisation to -23 LUFS (EBU R128)
  6. Multi-speaker / overlap detection (energy-based heuristic)
  7. Reverb / echo detection (RT60 estimate)
  8. Duration re-check (1s–20s)

Generates a quality report CSV and optionally cleans the dataset in-place.

Usage:
    python 05_evaluate_dataset.py --data-dir urdu_dataset_v2
    python 05_evaluate_dataset.py --data-dir urdu_dataset_v2 --clean
    python 05_evaluate_dataset.py --data-dir urdu_dataset_v2 --clean --snr-min 20 --lufs-target -23
"""

import argparse
import csv
import os
import sys

import librosa
import numpy as np
import noisereduce as nr
import pyloudnorm as pyln
import soundfile as sf

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
TARGET_SR = 22050
# 20 dB is ideal for studio audio; YouTube podcasts typically range 8-15 dB.
# Default to 10 dB to avoid discarding most clips from non-studio sources.
# Override with --snr-min 20 for cleaner sources.
SNR_MIN = 10.0
LUFS_TARGET = -23.0
TRUE_PEAK_LIMIT = -1.0  # dBTP
MIN_DURATION = 1.0
MAX_DURATION = 20.0
CLIPPING_THRESHOLD = 0.99  # samples above this are considered clipped
CLIPPING_RATIO_MAX = 0.001  # more than 0.1% clipped samples = flagged
REVERB_RT60_MAX = 1.5  # seconds — above this is too reverberant
ENERGY_VARIANCE_THRESHOLD = 15.0  # dB — high variance hints at multiple speakers


# ---------------------------------------------------------------------------
# Quality metrics
# ---------------------------------------------------------------------------

def estimate_snr(audio, sr):
    """Estimate SNR by comparing speech energy to silence energy using VAD-like approach."""
    frame_length = int(0.025 * sr)  # 25ms frames
    hop_length = int(0.010 * sr)    # 10ms hop

    # RMS energy per frame
    rms = librosa.feature.rms(y=audio, frame_length=frame_length, hop_length=hop_length)[0]
    rms_db = 20 * np.log10(rms + 1e-10)

    # Split into speech and noise using threshold
    threshold = np.median(rms_db) + 3  # adaptive threshold
    speech_frames = rms_db[rms_db >= threshold]
    noise_frames = rms_db[rms_db < threshold]

    if len(speech_frames) == 0 or len(noise_frames) == 0:
        return 0.0

    speech_power = np.mean(10 ** (speech_frames / 10))
    noise_power = np.mean(10 ** (noise_frames / 10))

    if noise_power < 1e-10:
        return 60.0  # essentially clean

    snr = 10 * np.log10(speech_power / noise_power)
    return float(snr)


def detect_clipping(audio):
    """Check for clipped/saturated samples."""
    clipped = np.sum(np.abs(audio) >= CLIPPING_THRESHOLD)
    ratio = clipped / len(audio) if len(audio) > 0 else 0
    peak_dbfs = 20 * np.log10(np.max(np.abs(audio)) + 1e-10)
    return {
        "clipped_samples": int(clipped),
        "clipped_ratio": float(ratio),
        "peak_dbfs": float(peak_dbfs),
        "is_clipped": ratio > CLIPPING_RATIO_MAX,
    }


def measure_loudness(audio, sr):
    """Measure integrated loudness in LUFS."""
    meter = pyln.Meter(sr)
    try:
        lufs = meter.integrated_loudness(audio)
    except Exception:
        lufs = -70.0
    return float(lufs)


def estimate_reverb(audio, sr):
    """Rough RT60 estimate from autocorrelation decay."""
    # Use autocorrelation of the energy envelope
    frame_length = int(0.025 * sr)
    hop_length = int(0.010 * sr)
    rms = librosa.feature.rms(y=audio, frame_length=frame_length, hop_length=hop_length)[0]

    if len(rms) < 10:
        return 0.0

    # Autocorrelation
    rms_norm = rms - np.mean(rms)
    autocorr = np.correlate(rms_norm, rms_norm, mode="full")
    autocorr = autocorr[len(autocorr) // 2:]
    if autocorr[0] == 0:
        return 0.0
    autocorr = autocorr / autocorr[0]

    # Find where autocorrelation drops below -60dB (0.001)
    decay_threshold = 0.001
    frame_rate = sr / hop_length
    for i, val in enumerate(autocorr):
        if val < decay_threshold:
            rt60 = i / frame_rate
            return float(rt60)

    return float(len(autocorr) / frame_rate)


def detect_multi_speaker(audio, sr):
    """Heuristic: high energy variance across segments suggests multiple speakers."""
    segment_dur = 0.5  # 500ms segments
    segment_samples = int(segment_dur * sr)
    n_segments = len(audio) // segment_samples

    if n_segments < 3:
        return {"energy_variance_db": 0.0, "likely_multi_speaker": False}

    energies = []
    for i in range(n_segments):
        seg = audio[i * segment_samples:(i + 1) * segment_samples]
        rms = np.sqrt(np.mean(seg ** 2) + 1e-10)
        energies.append(20 * np.log10(rms + 1e-10))

    variance = float(np.std(energies))
    return {
        "energy_variance_db": variance,
        "likely_multi_speaker": variance > ENERGY_VARIANCE_THRESHOLD,
    }


# ---------------------------------------------------------------------------
# Cleaning functions
# ---------------------------------------------------------------------------

def reduce_noise(audio, sr):
    """Apply noise reduction with conservative settings."""
    cleaned = nr.reduce_noise(
        y=audio, sr=sr,
        prop_decrease=0.8,
        stationary=True,
        n_fft=2048,
        hop_length=512,
    )
    return cleaned


def normalize_loudness(audio, sr, target_lufs=LUFS_TARGET):
    """Normalize to target LUFS with true-peak limiting."""
    meter = pyln.Meter(sr)
    current_lufs = meter.integrated_loudness(audio)

    if current_lufs < -70:
        return audio  # too quiet, don't amplify pure silence

    # Normalize loudness
    audio = pyln.normalize.loudness(audio, current_lufs, target_lufs)

    # True-peak limiter
    peak = np.max(np.abs(audio))
    true_peak_linear = 10 ** (TRUE_PEAK_LIMIT / 20)
    if peak > true_peak_linear:
        audio = audio * (true_peak_linear / peak)

    return audio


# ---------------------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------------------

def evaluate_clip(path, sr=TARGET_SR):
    """Run all quality checks on a single clip."""
    audio, file_sr = sf.read(path)

    # Resample if needed
    if file_sr != sr:
        audio = librosa.resample(audio, orig_sr=file_sr, target_sr=sr)

    # Mono
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    duration = len(audio) / sr
    snr = estimate_snr(audio, sr)
    clipping = detect_clipping(audio)
    lufs = measure_loudness(audio, sr)
    rt60 = estimate_reverb(audio, sr)
    multi_spk = detect_multi_speaker(audio, sr)

    # Determine pass/fail for each check
    issues = []
    if duration < MIN_DURATION:
        issues.append("too_short")
    if duration > MAX_DURATION:
        issues.append("too_long")
    if snr < SNR_MIN:
        issues.append(f"low_snr({snr:.1f})")
    if clipping["is_clipped"]:
        issues.append("clipped")
    if rt60 > REVERB_RT60_MAX:
        issues.append(f"reverb(rt60={rt60:.2f})")
    if multi_spk["likely_multi_speaker"]:
        issues.append("multi_speaker")

    return {
        "file": os.path.basename(path),
        "duration": round(duration, 2),
        "snr_db": round(snr, 1),
        "lufs": round(lufs, 1),
        "peak_dbfs": round(clipping["peak_dbfs"], 1),
        "clipped_ratio": round(clipping["clipped_ratio"], 5),
        "rt60_est": round(rt60, 3),
        "energy_var_db": round(multi_spk["energy_variance_db"], 1),
        "issues": "|".join(issues) if issues else "pass",
        "passed": len(issues) == 0,
    }


def clean_clip(path, sr=TARGET_SR):
    """Apply noise reduction and loudness normalization to a clip."""
    audio, file_sr = sf.read(path)

    if file_sr != sr:
        audio = librosa.resample(audio, orig_sr=file_sr, target_sr=sr)
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    # Noise reduction
    audio = reduce_noise(audio, sr)

    # Loudness normalization
    audio = normalize_loudness(audio, sr)

    # Clip to [-1, 1]
    audio = np.clip(audio, -1.0, 1.0)

    sf.write(path, audio, sr, subtype="PCM_16")
    return audio


def run_evaluation(data_dir, do_clean=False, snr_min=SNR_MIN, lufs_target=LUFS_TARGET):
    global SNR_MIN, LUFS_TARGET
    SNR_MIN = snr_min
    LUFS_TARGET = lufs_target

    train_dir = os.path.join(data_dir, "train")
    metadata_path = os.path.join(data_dir, "metadata.csv")
    report_path = os.path.join(data_dir, "quality_report.csv")

    if not os.path.isdir(train_dir):
        print(f"ERROR: {train_dir} not found")
        return

    wav_files = sorted([f for f in os.listdir(train_dir) if f.endswith(".wav")])
    print(f"[Evaluate] Scanning {len(wav_files)} clips in {train_dir}")
    print(f"  SNR threshold: {snr_min} dB")
    print(f"  LUFS target: {lufs_target}")
    print(f"  Clean mode: {'ON' if do_clean else 'OFF'}")

    results = []
    passed = 0
    failed = 0

    for i, fname in enumerate(wav_files):
        path = os.path.join(train_dir, fname)
        try:
            result = evaluate_clip(path)
            results.append(result)

            if result["passed"]:
                passed += 1
            else:
                failed += 1

            if (i + 1) % 50 == 0:
                print(f"  Evaluated {i + 1}/{len(wav_files)} "
                      f"(pass={passed}, fail={failed})")
        except Exception as e:
            print(f"  ERROR on {fname}: {e}")
            results.append({
                "file": fname, "duration": 0, "snr_db": 0, "lufs": -70,
                "peak_dbfs": 0, "clipped_ratio": 0, "rt60_est": 0,
                "energy_var_db": 0, "issues": f"error:{e}", "passed": False,
            })
            failed += 1

    # Write quality report
    if results:
        with open(report_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)
        print(f"\n[Report] Saved to {report_path}")

    # Summary
    print(f"\n{'='*50}")
    print(f"QUALITY REPORT SUMMARY")
    print(f"{'='*50}")
    print(f"  Total clips : {len(results)}")
    print(f"  Passed      : {passed}")
    print(f"  Failed      : {failed}")

    if results:
        snrs = [r["snr_db"] for r in results if r["snr_db"] > 0]
        lufs_vals = [r["lufs"] for r in results if r["lufs"] > -70]
        if snrs:
            print(f"  SNR range   : {min(snrs):.1f} – {max(snrs):.1f} dB (mean={np.mean(snrs):.1f})")
        if lufs_vals:
            print(f"  LUFS range  : {min(lufs_vals):.1f} – {max(lufs_vals):.1f} (mean={np.mean(lufs_vals):.1f})")

        # Issue breakdown
        issue_counts = {}
        for r in results:
            if r["issues"] != "pass":
                for iss in r["issues"].split("|"):
                    tag = iss.split("(")[0]
                    issue_counts[tag] = issue_counts.get(tag, 0) + 1
        if issue_counts:
            print(f"\n  Issue breakdown:")
            for tag, count in sorted(issue_counts.items(), key=lambda x: -x[1]):
                print(f"    {tag:20s}: {count}")

    # Clean mode: apply noise reduction + loudness normalization to passing clips,
    # remove failing clips from metadata
    if do_clean:
        print(f"\n[Clean] Applying noise reduction + loudness normalization...")
        passing_files = set()
        clean_count = 0

        for r in results:
            path = os.path.join(train_dir, r["file"])
            if not os.path.exists(path):
                continue

            if not r["passed"]:
                # Remove failing clip
                os.remove(path)
                continue

            passing_files.add(r["file"])
            try:
                clean_clip(path)
                clean_count += 1
                if clean_count % 50 == 0:
                    print(f"  Cleaned {clean_count} clips...")
            except Exception as e:
                print(f"  ERROR cleaning {r['file']}: {e}")

        print(f"  Cleaned {clean_count} clips")
        print(f"  Removed {failed} failing clips")

        # Update metadata.csv — keep only passing clips
        if os.path.exists(metadata_path):
            import pandas as pd
            df = pd.read_csv(metadata_path)
            before = len(df)
            df = df[df["file_name"].apply(
                lambda x: os.path.basename(x) in passing_files
            )].copy()
            df.to_csv(metadata_path, index=False)
            print(f"  Metadata: {before} → {len(df)} entries")

        # Re-evaluate cleaned clips to show improvement
        print(f"\n[Clean] Re-evaluating cleaned clips...")
        clean_wavs = sorted([f for f in os.listdir(train_dir) if f.endswith(".wav")])
        post_snrs = []
        post_lufs = []
        for fname in clean_wavs:
            try:
                r = evaluate_clip(os.path.join(train_dir, fname))
                if r["snr_db"] > 0:
                    post_snrs.append(r["snr_db"])
                if r["lufs"] > -70:
                    post_lufs.append(r["lufs"])
            except Exception:
                pass

        if post_snrs:
            print(f"  Post-clean SNR  : {min(post_snrs):.1f} – {max(post_snrs):.1f} dB (mean={np.mean(post_snrs):.1f})")
        if post_lufs:
            print(f"  Post-clean LUFS : {min(post_lufs):.1f} – {max(post_lufs):.1f} (mean={np.mean(post_lufs):.1f})")
            lufs_std = np.std(post_lufs)
            print(f"  LUFS consistency: std={lufs_std:.1f} dB {'(good)' if lufs_std < 2 else '(needs work)'}")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate and clean TTS dataset")
    parser.add_argument("--data-dir", required=True, help="Dataset directory (e.g. urdu_dataset_v2)")
    parser.add_argument("--clean", action="store_true", help="Apply noise reduction + loudness norm + remove bad clips")
    parser.add_argument("--snr-min", type=float, default=SNR_MIN, help=f"Minimum SNR in dB (default {SNR_MIN})")
    parser.add_argument("--lufs-target", type=float, default=LUFS_TARGET, help=f"Target LUFS (default {LUFS_TARGET})")
    args = parser.parse_args()

    run_evaluation(args.data_dir, do_clean=args.clean, snr_min=args.snr_min, lufs_target=args.lufs_target)
