"""
Step 7: Verify dataset loads correctly with HuggingFace datasets.

Usage:
    python 04_verify_dataset.py
"""

from datasets import load_dataset, Audio

DATASET_DIR = "urdu_dataset"


def verify():
    print("[Step 7.1] Loading dataset with audiofolder...")
    ds = load_dataset("audiofolder", data_dir=DATASET_DIR)

    print("[Step 7.2] Casting audio to 22050 Hz...")
    ds = ds.cast_column("audio", Audio(sampling_rate=22050))

    print(f"\n[Step 7.3] Dataset info:")
    print(ds)

    train = ds["train"]
    print(f"\n  Num examples: {len(train)}")
    print(f"  Features: {train.features}")

    sample = train[0]
    print(f"\n  Sample 0:")
    print(f"    file: {sample['audio']['path']}")
    print(f"    sr:   {sample['audio']['sampling_rate']}")
    print(f"    len:  {len(sample['audio']['array'])} samples")
    print(f"    text: {sample.get('transcription', 'N/A')}")

    print("\n[Step 7] DONE. Dataset is ready for fine-tuning.")
    return ds


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=DATASET_DIR)
    args = parser.parse_args()
    DATASET_DIR = args.data_dir
    verify()
