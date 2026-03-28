"""
Steps 5-6: Transcribe with Whisper + quality filter.

Usage:
    python 03_transcribe.py
"""

import os
import re
import glob
import pandas as pd
import whisper

CLIP_DIR = "urdu_dataset/train"
METADATA_PATH = "urdu_dataset/metadata.csv"
URDU_RANGE = re.compile(r"[\u0600-\u06FF]")


def transcribe_clips(clip_dir: str) -> pd.DataFrame:
    print("[Step 5.1] Loading Whisper large-v3...")
    # large-v3 needs ~10GB RAM. If it fails, fall back to medium.
    try:
        model = whisper.load_model("large-v3")
    except Exception:
        print("[Step 5.1] large-v3 failed, falling back to medium...")
        model = whisper.load_model("medium")

    wav_files = sorted(glob.glob(os.path.join(clip_dir, "*.wav")))
    print(f"[Step 5.2] Transcribing {len(wav_files)} clips...")

    rows = []
    for i, path in enumerate(wav_files):
        fname = os.path.basename(path)
        try:
            result = model.transcribe(
                path,
                language="ur",
                task="transcribe",
            )
            text = result["text"].strip()
            rows.append({"file_name": f"train/{fname}", "transcription": text})
            if (i + 1) % 20 == 0:
                print(f"  Transcribed {i + 1}/{len(wav_files)}")
        except Exception as e:
            print(f"  SKIP {fname}: {e}")
            continue

    df = pd.DataFrame(rows)
    print(f"[Step 5.3] Transcribed {len(df)} clips total")
    return df


def quality_filter(df: pd.DataFrame, clip_dir: str) -> pd.DataFrame:
    print(f"\n[Step 6.1] Quality filtering {len(df)} transcriptions...")
    initial = len(df)

    # Remove short transcriptions
    df = df[df["transcription"].str.len() >= 10].copy()
    after_short = len(df)

    # Remove non-Urdu (less than 50% Urdu characters)
    def urdu_ratio(text):
        if not text:
            return 0
        urdu_chars = len(URDU_RANGE.findall(text))
        return urdu_chars / len(text)

    df = df[df["transcription"].apply(urdu_ratio) >= 0.5].copy()
    after_urdu = len(df)

    # Remove duplicates
    df = df.drop_duplicates(subset="transcription").copy()
    after_dedup = len(df)

    # Remove orphaned audio files
    kept_basenames = set(os.path.basename(fn) for fn in df["file_name"].tolist())
    for f in os.listdir(clip_dir):
        if f.endswith(".wav") and f not in kept_basenames:
            os.remove(os.path.join(clip_dir, f))

    print(f"[Step 6.2] Filter results:")
    print(f"  Initial            : {initial}")
    print(f"  After short removal: {after_short}")
    print(f"  After Urdu filter  : {after_urdu}")
    print(f"  After dedup        : {after_dedup}")

    return df


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--clip-dir", default=CLIP_DIR)
    parser.add_argument("--metadata", default=METADATA_PATH)
    args = parser.parse_args()

    df = transcribe_clips(args.clip_dir)
    df = quality_filter(df, args.clip_dir)
    df.to_csv(args.metadata, index=False)
    print(f"\n[Steps 5-6] DONE. {len(df)} clips saved to {args.metadata}")
