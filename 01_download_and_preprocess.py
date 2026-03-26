"""
Step 2: Download YouTube audio and preprocess to 22050 Hz mono WAV.

Usage:
    python 01_download_and_preprocess.py --url "YOUTUBE_URL"
"""

import argparse
import os
import subprocess
import wave


def download_audio(url: str, output_dir: str = "raw_audio") -> str:
    os.makedirs(output_dir, exist_ok=True)
    output_template = os.path.join(output_dir, "podcast_raw.%(ext)s")

    print(f"[Step 2.1] Downloading audio from: {url}")
    # Use brew yt-dlp (newer version) if available
    ytdlp = "/opt/homebrew/bin/yt-dlp" if os.path.exists("/opt/homebrew/bin/yt-dlp") else "yt-dlp"
    subprocess.run([
        ytdlp,
        "--no-playlist",
        "-x",
        "--audio-format", "wav",
        "--audio-quality", "0",
        "-o", output_template,
        url,
    ], check=True)

    # Find the WAV file
    output_path = os.path.join(output_dir, "podcast_raw.wav")
    if not os.path.exists(output_path):
        for f in os.listdir(output_dir):
            if f.endswith(".wav"):
                os.rename(os.path.join(output_dir, f), output_path)
                break

    if not os.path.exists(output_path):
        raise FileNotFoundError(f"Download failed - no WAV in {output_dir}")

    print(f"[Step 2.1] Downloaded: {output_path}")
    return output_path


def preprocess_audio(input_path: str, output_dir: str = "raw_audio") -> str:
    output_path = os.path.join(output_dir, "podcast_22k_mono.wav")

    print("[Step 2.2] Converting to 22050 Hz mono WAV...")
    subprocess.run([
        "ffmpeg", "-y",
        "-i", input_path,
        "-ar", "22050",
        "-ac", "1",
        "-sample_fmt", "s16",
        output_path,
    ], check=True)

    file_size_mb = os.path.getsize(output_path) / (1024 * 1024)
    with wave.open(output_path, "r") as wf:
        duration_s = wf.getnframes() / wf.getframerate()

    print(f"[Step 2.2] Output: {output_path}")
    print(f"  Duration : {duration_s / 60:.1f} min ({duration_s:.0f}s)")
    print(f"  File size: {file_size_mb:.1f} MB")
    print(f"  Sample rate: 22050 Hz, mono")
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--output-dir", default="raw_audio")
    args = parser.parse_args()

    raw = download_audio(args.url, args.output_dir)
    preprocess_audio(raw, args.output_dir)
    print("\n[Step 2] DONE.")
