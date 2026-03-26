"""
Step 11: Test the fine-tuned model with sample Urdu sentences.
Also generates base model outputs for A/B comparison.

Usage:
    python 07_test_model.py
"""

import os
import torch
import soundfile as sf
from transformers import VitsModel, AutoTokenizer

FINETUNED_PATH = "./output/urdu-mms-finetuned"
BASE_MODEL = "facebook/mms-tts-urd-script_arabic"
OUTPUT_DIR = "./test_outputs"

SAMPLE_SENTENCES = [
    "آج کا موسم بہت اچھا ہے اور دھوپ نکلی ہوئی ہے",
    "پاکستان میں اردو سب سے زیادہ بولی جانے والی زبان ہے",
    "مصنوعی ذہانت کی مدد سے ہم بہت سے مسائل حل کر سکتے ہیں",
]


def generate(model, tokenizer, device, sentences, prefix):
    for i, text in enumerate(sentences):
        print(f"  Sample {i + 1}: {text}")
        inputs = tokenizer(text, return_tensors="pt").to(device)
        with torch.no_grad():
            output = model(**inputs)
        waveform = output.waveform.squeeze().cpu().numpy()
        out_path = os.path.join(OUTPUT_DIR, f"{prefix}_{i + 1}.wav")
        sf.write(out_path, waveform, model.config.sampling_rate)
        print(f"    -> {out_path} ({len(waveform) / model.config.sampling_rate:.1f}s)")


def test_model():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    # Base model
    print("[Step 11.1] Loading BASE model...")
    base_model = VitsModel.from_pretrained(BASE_MODEL).to(device).eval()
    base_tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    print(f"  Loaded on {device}")
    generate(base_model, base_tokenizer, device, SAMPLE_SENTENCES, "base")
    del base_model
    torch.mps.empty_cache() if device == "mps" else None

    # Fine-tuned model
    print("\n[Step 11.2] Loading FINE-TUNED model...")
    ft_model = VitsModel.from_pretrained(FINETUNED_PATH).to(device).eval()
    ft_tokenizer = AutoTokenizer.from_pretrained(FINETUNED_PATH)
    print(f"  Loaded on {device}")
    generate(ft_model, ft_tokenizer, device, SAMPLE_SENTENCES, "finetuned")

    print(f"\n[Step 11] DONE. Compare outputs in {OUTPUT_DIR}/")
    print("  Base:      afplay test_outputs/base_1.wav")
    print("  Finetuned: afplay test_outputs/finetuned_1.wav")


if __name__ == "__main__":
    test_model()
