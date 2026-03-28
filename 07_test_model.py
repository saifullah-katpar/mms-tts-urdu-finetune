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

BASE_MODEL = "facebook/mms-tts-urd-script_arabic"
FINETUNED_MODELS = {
    "vid1_30ep": "./output/urdu-mms-finetuned-v2",
    "vid2_5ep": "./output/v2-finetuned-5ep",
    "vid2_30ep": "./output/v2-finetuned-30ep",
}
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
    print("=" * 50)
    print("[1] Loading BASE model...")
    base_model = VitsModel.from_pretrained(BASE_MODEL).to(device).eval()
    base_tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    print(f"  Loaded on {device}")
    generate(base_model, base_tokenizer, device, SAMPLE_SENTENCES, "base")
    del base_model
    torch.mps.empty_cache() if device == "mps" else None

    # Fine-tuned models
    for idx, (name, path) in enumerate(FINETUNED_MODELS.items(), 2):
        print(f"\n{'=' * 50}")
        print(f"[{idx}] Loading FINE-TUNED model: {name} ({path})")
        if not os.path.exists(path):
            print(f"  SKIPPED - path not found")
            continue
        ft_model = VitsModel.from_pretrained(path).to(device).eval()
        ft_tokenizer = AutoTokenizer.from_pretrained(path)
        print(f"  Loaded on {device}")
        generate(ft_model, ft_tokenizer, device, SAMPLE_SENTENCES, name)
        del ft_model
        torch.mps.empty_cache() if device == "mps" else None

    print(f"\n{'=' * 50}")
    print(f"DONE. Compare outputs in {OUTPUT_DIR}/")
    print(f"  Base:           afplay test_outputs/base_1.wav")
    for name in FINETUNED_MODELS:
        print(f"  {name:14s}  afplay test_outputs/{name}_1.wav")


if __name__ == "__main__":
    test_model()
