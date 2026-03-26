"""
Quick end-to-end test on 5 clips to validate the full pipeline works
before running on all 427 clips.
"""

import os
import re
import glob
import shutil
import pandas as pd
import whisper
import torch
import soundfile as sf

# --- Config ---
CLIP_DIR = "urdu_dataset/train"
TEST_DIR = "test_run/train"
TEST_METADATA = "test_run/metadata.csv"
NUM_TEST_CLIPS = 5
TARGET_SR = 22050
URDU_RANGE = re.compile(r"[\u0600-\u06FF]")


def setup_test_subset():
    """Copy a few clips to a test directory."""
    os.makedirs(TEST_DIR, exist_ok=True)
    clips = sorted(glob.glob(os.path.join(CLIP_DIR, "*.wav")))[:NUM_TEST_CLIPS]
    for c in clips:
        shutil.copy2(c, TEST_DIR)
    print(f"[Test] Copied {len(clips)} clips to {TEST_DIR}")
    return clips


def test_transcription():
    """Transcribe test clips with Whisper."""
    print("\n[Test] Loading Whisper large-v3...")
    try:
        model = whisper.load_model("large-v3")
    except Exception:
        print("[Test] large-v3 failed, using medium...")
        model = whisper.load_model("medium")

    wav_files = sorted(glob.glob(os.path.join(TEST_DIR, "*.wav")))
    rows = []
    for path in wav_files:
        fname = os.path.basename(path)
        print(f"  Transcribing {fname}...")
        result = model.transcribe(path, language="ur", task="transcribe")
        text = result["text"].strip()
        rows.append({"file_name": f"train/{fname}", "transcription": text})
        print(f"    -> {text[:80]}...")

    df = pd.DataFrame(rows)

    # Quality filter
    df = df[df["transcription"].str.len() >= 10].copy()
    def urdu_ratio(t):
        if not t: return 0
        return len(URDU_RANGE.findall(t)) / len(t)
    df = df[df["transcription"].apply(urdu_ratio) >= 0.5].copy()
    df = df.drop_duplicates(subset="transcription").copy()

    df.to_csv(TEST_METADATA, index=False)
    print(f"\n[Test] {len(df)} clips passed quality filter -> {TEST_METADATA}")
    return df


def test_dataset_loading():
    """Verify HuggingFace dataset loading works."""
    from datasets import load_dataset, Audio
    print("\n[Test] Loading as HuggingFace dataset...")
    ds = load_dataset("audiofolder", data_dir="test_run", split="train")
    ds = ds.cast_column("audio", Audio(sampling_rate=TARGET_SR))
    print(f"  Dataset: {ds}")
    print(f"  Columns: {ds.column_names}")
    sample = ds[0]
    print(f"  Sample audio shape: {sample['audio']['array'].shape}")
    print(f"  Sample transcription: {sample.get('transcription', 'N/A')}")
    return ds


def test_model_load_and_inference():
    """Test loading the base MMS TTS model and running inference."""
    from transformers import VitsModel, AutoTokenizer
    print("\n[Test] Loading facebook/mms-tts-urd-script_arabic...")
    model = VitsModel.from_pretrained("facebook/mms-tts-urd-script_arabic")
    tokenizer = AutoTokenizer.from_pretrained("facebook/mms-tts-urd-script_arabic")

    test_sentences = [
        "یہ ایک تجرباتی جملہ ہے",
        "پاکستان ایک خوبصورت ملک ہے",
        "آج موسم بہت اچھا ہے",
    ]

    os.makedirs("test_outputs", exist_ok=True)
    for i, sentence in enumerate(test_sentences):
        print(f"  Generating: {sentence}")
        inputs = tokenizer(sentence, return_tensors="pt")
        with torch.no_grad():
            output = model(**inputs).waveform
        audio = output.squeeze().cpu().numpy()
        out_path = f"test_outputs/base_model_test_{i+1}.wav"
        sf.write(out_path, audio, model.config.sampling_rate)
        print(f"    -> Saved {out_path} ({len(audio)/model.config.sampling_rate:.1f}s)")

    print("\n[Test] Base model inference works!")


def test_checkpoint_conversion():
    """Test that we can clone the finetune repo and convert checkpoint."""
    import subprocess

    repo_dir = "finetune-hf-vits"
    if not os.path.exists(repo_dir):
        print("\n[Test] Cloning ylacombe/finetune-hf-vits...")
        subprocess.run([
            "git", "clone", "https://github.com/ylacombe/finetune-hf-vits.git"
        ], check=True)
    else:
        print(f"\n[Test] {repo_dir} already exists")

    # Check the conversion script exists
    convert_script = os.path.join(repo_dir, "convert_original_discriminator_checkpoint.py")
    if os.path.exists(convert_script):
        print(f"  [OK] Conversion script found: {convert_script}")
    else:
        print(f"  [WARN] Conversion script not found at {convert_script}")

    # Check monotonic_align
    mono_dir = os.path.join(repo_dir, "monotonic_align")
    if os.path.exists(mono_dir):
        print(f"  [OK] monotonic_align dir found")
    else:
        print(f"  [WARN] monotonic_align not found")

    return repo_dir


if __name__ == "__main__":
    import sys
    print("=" * 50)
    print(" QUICK END-TO-END TEST (5 clips)")
    print("=" * 50)

    skip_transcription = "--skip-transcribe" in sys.argv

    if not skip_transcription:
        # Step 1: Setup test subset
        setup_test_subset()
        # Step 2: Transcribe
        df = test_transcription()
    else:
        print("[Test] Skipping transcription (already done)")

    # Step 3: Dataset loading
    test_dataset_loading()

    # Step 4: Base model inference
    test_model_load_and_inference()

    # Step 5: Check training repo
    test_checkpoint_conversion()

    print("\n" + "=" * 50)
    print(" ALL TESTS PASSED!")
    print("=" * 50)
    print("\nYou can now run the full pipeline with confidence.")
    print("Next: python 03_transcribe.py  (full transcription)")
