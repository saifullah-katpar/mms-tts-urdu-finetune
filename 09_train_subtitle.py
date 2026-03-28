"""
Train on a new dataset. Runs a quick test iteration by default,
or a full training run with --full.

Usage:
    python 09_train_subtitle.py --dataset ./urdu_dataset_v2              # quick (5 epochs)
    python 09_train_subtitle.py --dataset ./urdu_dataset_v2 --full       # full (30 epochs)
    python 09_train_subtitle.py --dataset ./urdu_dataset_v2 --epochs 10  # custom
"""

import argparse
import json
import os
import subprocess
import sys

CONFIG_PATH = "training_config_v2.json"
REPO_DIR = "finetune-hf-vits"


def create_config(dataset_dir: str, epochs: int, output_name: str):
    print(f"[Config] {epochs} epochs on {dataset_dir}")

    config = {
        # ModelArguments
        "model_name_or_path": os.path.abspath("./urd-arabic-train"),

        # DataTrainingArguments
        "dataset_name": os.path.abspath(dataset_dir),
        "project_name": "urdu_v2_finetune",
        "text_column_name": "transcription",
        "audio_column_name": "audio",
        "max_duration_in_seconds": 15.0,
        "min_duration_in_seconds": 3.0,
        "max_tokens_length": 450,
        "overwrite_cache": True,

        # Training arguments
        "output_dir": os.path.abspath(f"./output/{output_name}"),
        "overwrite_output_dir": True,
        "num_train_epochs": epochs,
        "per_device_train_batch_size": 4,
        "gradient_accumulation_steps": 4,
        "learning_rate": 2e-4,
        "warmup_steps": 20,
        "fp16": False,
        "do_train": True,
        "logging_steps": 5,
        "save_steps": 50,
        "save_total_limit": 10,
        "seed": 42,
        "dataloader_num_workers": 2,
        "report_to": "none",
        "remove_unused_columns": False,

        # VITS-specific (tuned to avoid overfitting)
        "do_step_schedule_per_epoch": True,
        "lr_decay": 0.999875,
        "weight_duration": 1.0,
        "weight_kl": 1.5,
        "weight_mel": 15.0,
        "weight_disc": 3.0,
        "weight_gen": 1.0,
        "weight_fmaps": 1.0,
    }

    with open(CONFIG_PATH, "w") as f:
        json.dump(config, f, indent=2)

    print(f"  Config saved to {CONFIG_PATH}")
    print(f"  Dataset: {config['dataset_name']}")
    print(f"  Output: {config['output_dir']}")
    print(f"  Epochs: {epochs}, Batch: 4, Grad accum: 4")
    return config


def run_training():
    print("\n[Training] Starting fine-tuning...")

    abs_config = os.path.abspath(CONFIG_PATH)
    abs_repo = os.path.abspath(REPO_DIR)

    cmd = [sys.executable, "run_vits_finetuning.py", abs_config]

    print(f"  Running from {abs_repo}")
    env = os.environ.copy()
    env["PYTHONPATH"] = abs_repo + ":" + env.get("PYTHONPATH", "")

    process = subprocess.run(cmd, check=False, env=env, cwd=abs_repo)

    if process.returncode != 0:
        print("[Training] Failed! Retrying with smaller batch...")
        with open(CONFIG_PATH) as f:
            config = json.load(f)
        config["per_device_train_batch_size"] = 2
        config["gradient_accumulation_steps"] = 8
        with open(CONFIG_PATH, "w") as f:
            json.dump(config, f, indent=2)
        process = subprocess.run(cmd, check=True, env=env, cwd=abs_repo)

    print("[Training] Complete!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, help="Path to dataset dir")
    parser.add_argument("--full", action="store_true", help="Full 30 epoch run")
    parser.add_argument("--epochs", type=int, default=None, help="Custom epoch count")
    args = parser.parse_args()

    epochs = args.epochs or (30 if args.full else 5)
    output_name = f"v2-finetuned-{epochs}ep"

    create_config(args.dataset, epochs, output_name)
    run_training()
