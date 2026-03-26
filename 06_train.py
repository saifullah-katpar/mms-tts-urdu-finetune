"""
Steps 9-10: Create training config and run fine-tuning.

Usage:
    python 06_train.py
"""

import json
import os
import subprocess
import sys

CONFIG_PATH = "training_config.json"
REPO_DIR = "finetune-hf-vits"


def create_config():
    print("[Step 9] Creating training config...")

    config = {
        # ModelArguments
        "model_name_or_path": os.path.abspath("./urd-arabic-train"),

        # DataTrainingArguments
        "dataset_name": os.path.abspath("./urdu_dataset"),
        "project_name": "urdu_mms_finetune",
        "text_column_name": "transcription",
        "audio_column_name": "audio",
        "max_duration_in_seconds": 15.0,
        "min_duration_in_seconds": 3.0,
        "max_tokens_length": 450,
        "overwrite_cache": True,

        # VITSTrainingArguments (extends TrainingArguments)
        "output_dir": os.path.abspath("./output/urdu-mms-finetuned-v2"),
        "overwrite_output_dir": True,
        "num_train_epochs": 30,
        "per_device_train_batch_size": 4,
        "gradient_accumulation_steps": 4,
        "learning_rate": 2e-4,
        "warmup_steps": 50,
        "fp16": False,
        "do_train": True,
        "logging_steps": 10,
        "save_steps": 50,
        "save_total_limit": 15,
        "seed": 42,
        "dataloader_num_workers": 2,
        "report_to": "none",
        "remove_unused_columns": False,

        # VITS-specific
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

    print(f"[Step 9] Config saved to {CONFIG_PATH}")
    for k, v in config.items():
        print(f"  {k}: {v}")
    return config


def run_training():
    print("\n[Step 10] Starting fine-tuning...")

    train_script = os.path.join(REPO_DIR, "run_vits_finetuning.py")
    if not os.path.exists(train_script):
        print(f"  ERROR: {train_script} not found!")
        sys.exit(1)

    # The script expects the JSON config as sys.argv[1]
    # Run from inside the repo dir so imports (utils, monotonic_align) resolve
    abs_script = os.path.abspath(train_script)
    abs_config = os.path.abspath(CONFIG_PATH)
    abs_repo = os.path.abspath(REPO_DIR)

    cmd = [sys.executable, "run_vits_finetuning.py", abs_config]

    print(f"  Running from {abs_repo}: {' '.join(cmd)}")
    env = os.environ.copy()
    env["PYTHONPATH"] = abs_repo + ":" + env.get("PYTHONPATH", "")

    process = subprocess.run(cmd, check=False, env=env, cwd=abs_repo)

    if process.returncode != 0:
        print("[Step 10] Training failed! Retrying with smaller batch...")
        with open(CONFIG_PATH) as f:
            config = json.load(f)
        config["per_device_train_batch_size"] = 2
        config["gradient_accumulation_steps"] = 8
        with open(CONFIG_PATH, "w") as f:
            json.dump(config, f, indent=2)

        process = subprocess.run(cmd, check=True, env=env, cwd=abs_repo)

    print("[Step 10] Training complete!")


if __name__ == "__main__":
    create_config()
    run_training()
