"""
Steps 3-4: VAD segmentation + filtering bad clips.

Usage:
    python 02_segment_and_filter.py
"""

import os
import numpy as np
import soundfile as sf
import torch
import torchaudio
import librosa

MIN_DURATION = 3.0
MAX_DURATION = 15.0
TARGET_SR = 22050
SPECTRAL_FLATNESS_THRESHOLD = 0.15


def run_vad_segmentation(input_path: str, output_dir: str) -> list:
    print("[Step 3.1] Loading Silero VAD model...")
    model, utils = torch.hub.load(
        "snakers4/silero-vad", "silero_vad",
        force_reload=False, onnx=False,
    )
    get_speech_timestamps = utils[0]
    read_audio = utils[2]

    print("[Step 3.2] Running VAD...")
    wav_16k = read_audio(input_path, sampling_rate=16000)
    speech_timestamps = get_speech_timestamps(
        wav_16k, model, sampling_rate=16000,
        min_speech_duration_ms=500,
        max_speech_duration_s=MAX_DURATION + 2,
        min_silence_duration_ms=300,
        speech_pad_ms=150,
    )
    print(f"[Step 3.2] Found {len(speech_timestamps)} speech segments")

    # Load 22050 Hz version
    audio_22k, sr = torchaudio.load(input_path)
    if sr != TARGET_SR:
        audio_22k = torchaudio.transforms.Resample(sr, TARGET_SR)(audio_22k)
    audio_22k = audio_22k.squeeze(0).numpy()

    os.makedirs(output_dir, exist_ok=True)
    clip_paths = []
    idx = 0

    for ts in speech_timestamps:
        start_s = ts["start"] / 16000
        end_s = ts["end"] / 16000
        duration = end_s - start_s

        if duration > MAX_DURATION:
            pos = start_s
            while pos < end_s:
                seg_end = min(pos + MAX_DURATION, end_s)
                if seg_end - pos >= MIN_DURATION:
                    clip = audio_22k[int(pos * TARGET_SR):int(seg_end * TARGET_SR)]
                    path = os.path.join(output_dir, f"clip_{idx:05d}.wav")
                    sf.write(path, clip, TARGET_SR)
                    clip_paths.append(path)
                    idx += 1
                pos += MAX_DURATION
        elif duration >= MIN_DURATION:
            clip = audio_22k[int(start_s * TARGET_SR):int(end_s * TARGET_SR)]
            path = os.path.join(output_dir, f"clip_{idx:05d}.wav")
            sf.write(path, clip, TARGET_SR)
            clip_paths.append(path)
            idx += 1

    print(f"[Step 3.3] Created {len(clip_paths)} clips")
    return clip_paths


def filter_clips(clip_paths: list) -> list:
    print(f"\n[Step 4.1] Filtering {len(clip_paths)} clips...")
    kept = []
    removed_music = 0
    removed_duration = 0

    for path in clip_paths:
        audio, sr = librosa.load(path, sr=TARGET_SR)
        duration = len(audio) / sr

        if duration < MIN_DURATION or duration > MAX_DURATION:
            os.remove(path)
            removed_duration += 1
            continue

        flatness = librosa.feature.spectral_flatness(y=audio)
        if float(np.mean(flatness)) > SPECTRAL_FLATNESS_THRESHOLD:
            os.remove(path)
            removed_music += 1
            continue

        kept.append(path)

    print(f"[Step 4.2] Removed (music/noise): {removed_music}")
    print(f"  Removed (duration): {removed_duration}")
    print(f"  Remaining clips   : {len(kept)}")
    return kept


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="raw_audio/podcast_22k_mono.wav")
    parser.add_argument("--output", default="urdu_dataset/train")
    args = parser.parse_args()

    clips = run_vad_segmentation(args.input, args.output)
    kept = filter_clips(clips)
    print(f"\n[Steps 3-4] DONE. {len(kept)} clean clips.")
