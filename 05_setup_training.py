"""
Step 8: Clone finetune-hf-vits repo, build monotonic_align, convert discriminator checkpoint.

Usage:
    python 05_setup_training.py
"""

import os
import subprocess
import sys


REPO_URL = "https://github.com/ylacombe/finetune-hf-vits.git"
REPO_DIR = "finetune-hf-vits"
LANG_CODE = "urd-script_arabic"
OUTPUT_DIR = "urd-arabic-train"


def clone_repo():
    if os.path.exists(REPO_DIR):
        print(f"[Step 8.1] Repo already exists at {REPO_DIR}, pulling latest...")
        subprocess.run(["git", "-C", REPO_DIR, "pull"], check=True)
    else:
        print(f"[Step 8.1] Cloning {REPO_URL}...")
        subprocess.run(["git", "clone", REPO_URL], check=True)


def build_monotonic_align():
    print("[Step 8.2] Building monotonic_align Cython extension...")
    mono_dir = os.path.join(REPO_DIR, "monotonic_align")
    if not os.path.exists(mono_dir):
        print(f"  WARNING: {mono_dir} not found, skipping build")
        return

    subprocess.run(
        [sys.executable, "setup.py", "build_ext", "--inplace"],
        cwd=mono_dir, check=True,
    )
    print("[Step 8.2] Build successful.")


def convert_checkpoint():
    print(f"[Step 8.3] Converting discriminator checkpoint for {LANG_CODE}...")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    script = os.path.join(REPO_DIR, "convert_original_discriminator_checkpoint.py")
    if not os.path.exists(script):
        print(f"  ERROR: {script} not found!")
        print("  Checking repo contents...")
        for f in os.listdir(REPO_DIR):
            print(f"    {f}")
        sys.exit(1)

    subprocess.run([
        sys.executable, script,
        "--language_code", LANG_CODE,
        "--pytorch_dump_folder_path", OUTPUT_DIR,
    ], check=True)

    print(f"[Step 8.3] Checkpoint saved to {OUTPUT_DIR}/")


if __name__ == "__main__":
    clone_repo()
    build_monotonic_align()
    convert_checkpoint()
    print("\n[Step 8] DONE. Training checkpoint ready.")
