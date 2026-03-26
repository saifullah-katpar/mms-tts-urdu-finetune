"""
Step 11: Test the fine-tuned model with sample Urdu sentences.

Usage:
    python 07_test_model.py
"""

import os
import torch
import soundfile as sf
from transformers import VitsModel, AutoTokenizer

MODEL_PATH = "./output/urdu-mms-finetuned"
OUTPUT_DIR = "./test_outputs"

SAMPLE_SENTENCES = [
    "آج کا موسم بہت اچھا ہے اور دھوپ نکلی ہوئی ہے",
    "پاکستان میں اردو سب سے زیادہ بولی جانے والی زبان ہے",
    "مصنوعی ذہانت کی مدد سے ہم بہت سے مسائل حل کر سکتے ہیں",
]


def test_model():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("[Step 11.1] Loading fine-tuned model...")
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    try:
        model = VitsModel.from_pretrained(MODEL_PATH).to(device)
        tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    except Exception as e:
        print(f"  Failed to load from {MODEL_PATH}: {e}")
        print("  Trying last checkpoint...")
        checkpoints = sorted(
            [d for d in os.listdir(MODEL_PATH) if d.startswith("checkpoint-")],
            key=lambda x: int(x.split("-")[1]),
        )
        if checkpoints:
            ckpt_path = os.path.join(MODEL_PATH, checkpoints[-1])
            model = VitsModel.from_pretrained(ckpt_path).to(device)
            tokenizer = AutoTokenizer.from_pretrained(ckpt_path)
        else:
            raise

    model.eval()
    print(f"  Model loaded on {device}")

    print("\n[Step 11.2] Generating speech...")
    for i, text in enumerate(SAMPLE_SENTENCES):
        print(f"\n  Sample {i + 1}: {text}")
        inputs = tokenizer(text, return_tensors="pt").to(device)

        with torch.no_grad():
            output = model(**inputs)

        waveform = output.waveform.squeeze().cpu().numpy()
        out_path = os.path.join(OUTPUT_DIR, f"test_output_{i + 1}.wav")
        sf.write(out_path, waveform, model.config.sampling_rate)
        print(f"  Saved: {out_path} ({len(waveform) / model.config.sampling_rate:.1f}s)")

    print(f"\n[Step 11] DONE. Outputs saved to {OUTPUT_DIR}/")
    print("Play them with: afplay test_outputs/test_output_1.wav")


if __name__ == "__main__":
    test_model()
