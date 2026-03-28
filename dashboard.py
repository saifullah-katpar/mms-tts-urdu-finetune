"""
TTS Fine-Tuning Dashboard — All-in-one Gradio interface for:
  Tab 1: Dataset management (list, download new, open curator)
  Tab 2: Training configuration & live metrics
  Tab 3: Model comparison & checkpoint testing
  Tab 4: Evaluation & issue tagging

Usage:
    python dashboard.py
    python dashboard.py --port 7860

Opens at http://localhost:7860
"""

import argparse
import csv
import glob as globmod
import json
import os
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import gradio as gr
import numpy as np
import soundfile as sf
import torch

# Monkey-patch gradio_client bug with pydantic v2 + Python 3.9
# (additionalProperties can be bool, but code does `"const" in schema`)
try:
    import gradio_client.utils as _gc_utils
    _orig_get_type = _gc_utils.get_type
    def _patched_get_type(schema):
        if isinstance(schema, bool):
            return "Any"
        return _orig_get_type(schema)
    _gc_utils.get_type = _patched_get_type

    _orig_json_schema = _gc_utils._json_schema_to_python_type
    def _patched_json_schema(schema, defs=None):
        if isinstance(schema, bool):
            return "Any"
        return _orig_json_schema(schema, defs)
    _gc_utils._json_schema_to_python_type = _patched_json_schema
except Exception:
    pass

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_MODEL_ID = "facebook/mms-tts-urd-script_arabic"
LOCAL_BASE_MODEL = os.path.join(BASE_DIR, "urd-arabic-train")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
TRAINING_REPO = os.path.join(BASE_DIR, "finetune-hf-vits")
CONFIG_PATH = os.path.join(BASE_DIR, "training_config_v2.json")
EVAL_LOG = os.path.join(BASE_DIR, "evaluation_log.json")

# Global state
_training_process = None
_training_log = []
_training_lock = threading.Lock()

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def find_datasets():
    """Find all urdu_dataset* directories."""
    dirs = sorted(globmod.glob(os.path.join(BASE_DIR, "urdu_dataset*")))
    results = []
    for d in dirs:
        meta = os.path.join(d, "metadata.csv")
        clip_count = 0
        if os.path.exists(meta):
            with open(meta) as f:
                clip_count = sum(1 for _ in f) - 1  # minus header
        train_dir = os.path.join(d, "train")
        total_dur = 0.0
        if os.path.isdir(train_dir):
            for wav in globmod.glob(os.path.join(train_dir, "*.wav")):
                try:
                    info = sf.info(wav)
                    total_dur += info.duration
                except Exception:
                    pass
        name = os.path.basename(d)
        results.append({
            "name": name,
            "path": d,
            "clips": clip_count,
            "duration_min": round(total_dur / 60, 1),
        })
    return results


def find_models():
    """Find all fine-tuned models in output/."""
    if not os.path.isdir(OUTPUT_DIR):
        return []
    results = []
    for name in sorted(os.listdir(OUTPUT_DIR)):
        model_dir = os.path.join(OUTPUT_DIR, name)
        if not os.path.isdir(model_dir):
            continue
        has_model = os.path.exists(os.path.join(model_dir, "config.json"))
        checkpoints = sorted(
            [c for c in os.listdir(model_dir) if c.startswith("checkpoint-")],
            key=lambda x: int(x.split("-")[1]) if x.split("-")[1].isdigit() else 0,
        )
        results.append({
            "name": name,
            "path": model_dir,
            "ready": has_model,
            "checkpoints": checkpoints,
        })
    return results


def load_eval_log():
    if os.path.exists(EVAL_LOG):
        with open(EVAL_LOG) as f:
            return json.load(f)
    return []


def save_eval_log(log):
    with open(EVAL_LOG, "w") as f:
        json.dump(log, f, indent=2, ensure_ascii=False)


def parse_training_logs(model_dir):
    """Parse trainer_state.json for loss curves."""
    state_path = os.path.join(model_dir, "trainer_state.json")
    if not os.path.exists(state_path):
        return None
    with open(state_path) as f:
        state = json.load(f)
    logs = state.get("log_history", [])
    steps, losses = [], []
    for entry in logs:
        if "loss" in entry and "step" in entry:
            steps.append(entry["step"])
            losses.append(entry["loss"])
    if not steps:
        return None
    return {"steps": steps, "losses": losses}


# ---------------------------------------------------------------------------
# Tab 1: Datasets
# ---------------------------------------------------------------------------

def refresh_datasets():
    datasets = find_datasets()
    if not datasets:
        return "No datasets found.", gr.update(choices=[])
    rows = []
    for ds in datasets:
        rows.append(f"**{ds['name']}** — {ds['clips']} clips, {ds['duration_min']} min")
    choices = [ds["name"] for ds in datasets]
    return "\n\n".join(rows), gr.update(choices=choices, value=choices[0] if choices else None)


def download_new_dataset(url, dataset_name):
    if not url or not url.strip():
        return "Please provide a YouTube URL."
    if not dataset_name or not dataset_name.strip():
        return "Please provide a dataset name."

    dataset_dir = os.path.join(BASE_DIR, dataset_name.strip())
    audio_dir = os.path.join(BASE_DIR, f"raw_audio_{dataset_name.strip()}")

    steps = [
        ("Downloading audio...", [
            sys.executable, os.path.join(BASE_DIR, "01_download_and_preprocess.py"),
            "--url", url.strip(), "--output-dir", audio_dir
        ]),
        ("Segmenting with VAD...", [
            sys.executable, os.path.join(BASE_DIR, "02_segment_and_filter.py"),
            "--input", os.path.join(audio_dir, "podcast_22k_mono.wav"),
            "--output", os.path.join(dataset_dir, "train")
        ]),
        ("Transcribing with Whisper...", [
            sys.executable, os.path.join(BASE_DIR, "03_transcribe.py"),
            "--clip-dir", os.path.join(dataset_dir, "train"),
            "--metadata", os.path.join(dataset_dir, "metadata.csv")
        ]),
        ("Verifying dataset...", [
            sys.executable, os.path.join(BASE_DIR, "04_verify_dataset.py"),
            "--data-dir", dataset_dir
        ]),
        ("Evaluating quality (SNR, loudness, clipping)...", [
            sys.executable, os.path.join(BASE_DIR, "05_evaluate_dataset.py"),
            "--data-dir", dataset_dir
        ]),
    ]

    log_lines = []
    for i, (msg, cmd) in enumerate(steps):
        log_lines.append(f"[{i+1}/{len(steps)}] {msg}")
        try:
            result = subprocess.run(
                cmd, capture_output=True, text=True, timeout=1800,
                cwd=BASE_DIR
            )
            if result.returncode != 0:
                log_lines.append(f"  ERROR: {result.stderr[-500:]}")
                return "\n".join(log_lines)
            log_lines.append(f"  Done.")
        except subprocess.TimeoutExpired:
            log_lines.append(f"  TIMEOUT after 30 min")
            return "\n".join(log_lines)

    log_lines.append(f"\nDataset ready at {dataset_dir}")
    return "\n".join(log_lines)


def open_clip_curator(dataset_name):
    if not dataset_name:
        return "Select a dataset first."
    data_dir = os.path.join(BASE_DIR, dataset_name)
    if not os.path.isdir(data_dir):
        return f"Dataset directory not found: {data_dir}"
    # Launch clip curator in background
    subprocess.Popen(
        [sys.executable, os.path.join(BASE_DIR, "clip_curator.py"),
         "--data-dir", data_dir, "--port", "5000"],
        cwd=BASE_DIR
    )
    return f"Clip Curator launched for **{dataset_name}** at http://localhost:5000"


def evaluate_dataset(dataset_name, snr_min):
    if not dataset_name:
        return "Select a dataset first.", None
    data_dir = os.path.join(BASE_DIR, dataset_name)
    if not os.path.isdir(data_dir):
        return f"Dataset not found: {data_dir}", None

    cmd = [
        sys.executable, os.path.join(BASE_DIR, "05_evaluate_dataset.py"),
        "--data-dir", data_dir, "--snr-min", str(snr_min),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=600, cwd=BASE_DIR)
    output = result.stdout + result.stderr

    # Load quality report for chart
    report_path = os.path.join(data_dir, "quality_report.csv")
    chart = None
    if os.path.exists(report_path):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import csv as csv_mod
        with open(report_path) as f:
            rows = list(csv_mod.DictReader(f))
        if rows:
            snrs = [float(r["snr_db"]) for r in rows if float(r["snr_db"]) > 0]
            lufs_vals = [float(r["lufs"]) for r in rows if float(r["lufs"]) > -70]
            fig, axes = plt.subplots(1, 3, figsize=(14, 4))
            if snrs:
                axes[0].hist(snrs, bins=20, color="#4CAF50", edgecolor="white")
                axes[0].axvline(snr_min, color="red", linestyle="--", label=f"min={snr_min}")
                axes[0].set_title("SNR Distribution (dB)")
                axes[0].legend()
            if lufs_vals:
                axes[1].hist(lufs_vals, bins=20, color="#2196F3", edgecolor="white")
                axes[1].axvline(-23, color="red", linestyle="--", label="target=-23")
                axes[1].set_title("Loudness (LUFS)")
                axes[1].legend()
            # Pass/fail pie
            passed = sum(1 for r in rows if r["passed"] == "True")
            failed = len(rows) - passed
            axes[2].pie([passed, failed], labels=[f"Pass ({passed})", f"Fail ({failed})"],
                       colors=["#4CAF50", "#f44336"], autopct="%1.0f%%")
            axes[2].set_title("Quality Gate")
            fig.tight_layout()
            chart = fig

    return output[-3000:], chart


def clean_dataset(dataset_name, snr_min):
    if not dataset_name:
        return "Select a dataset first."
    data_dir = os.path.join(BASE_DIR, dataset_name)
    if not os.path.isdir(data_dir):
        return f"Dataset not found: {data_dir}"

    cmd = [
        sys.executable, os.path.join(BASE_DIR, "05_evaluate_dataset.py"),
        "--data-dir", data_dir, "--clean", "--snr-min", str(snr_min),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=1200, cwd=BASE_DIR)
    return (result.stdout + result.stderr)[-3000:]


# ---------------------------------------------------------------------------
# Tab 2: Training
# ---------------------------------------------------------------------------

def get_training_defaults():
    if os.path.exists(CONFIG_PATH):
        with open(CONFIG_PATH) as f:
            return json.load(f)
    return {}


def start_training(
    dataset_name, output_name, epochs, batch_size, grad_accum,
    lr, warmup, weight_mel, weight_kl, weight_disc, save_steps
):
    global _training_process, _training_log

    with _training_lock:
        if _training_process and _training_process.poll() is None:
            return "Training already running! Stop it first.", ""

    dataset_dir = os.path.join(BASE_DIR, dataset_name)
    if not os.path.isdir(dataset_dir):
        return f"Dataset not found: {dataset_dir}", ""

    config = {
        "model_name_or_path": os.path.abspath(LOCAL_BASE_MODEL),
        "dataset_name": os.path.abspath(dataset_dir),
        "project_name": "urdu_finetune",
        "text_column_name": "transcription",
        "audio_column_name": "audio",
        "max_duration_in_seconds": 15.0,
        "min_duration_in_seconds": 3.0,
        "max_tokens_length": 450,
        "overwrite_cache": True,
        "output_dir": os.path.abspath(os.path.join(OUTPUT_DIR, output_name)),
        "overwrite_output_dir": True,
        "num_train_epochs": int(epochs),
        "per_device_train_batch_size": int(batch_size),
        "gradient_accumulation_steps": int(grad_accum),
        "learning_rate": float(lr),
        "warmup_steps": int(warmup),
        "fp16": False,
        "do_train": True,
        "logging_steps": 5,
        "save_steps": int(save_steps),
        "save_total_limit": 10,
        "seed": 42,
        "dataloader_num_workers": 2,
        "report_to": "none",
        "remove_unused_columns": False,
        "do_step_schedule_per_epoch": True,
        "lr_decay": 0.999875,
        "weight_duration": 1.0,
        "weight_kl": float(weight_kl),
        "weight_mel": float(weight_mel),
        "weight_disc": float(weight_disc),
        "weight_gen": 1.0,
        "weight_fmaps": 1.0,
    }

    with open(CONFIG_PATH, "w") as f:
        json.dump(config, f, indent=2)

    abs_config = os.path.abspath(CONFIG_PATH)
    abs_repo = os.path.abspath(TRAINING_REPO)
    cmd = [sys.executable, "run_vits_finetuning.py", abs_config]
    env = os.environ.copy()
    env["PYTHONPATH"] = abs_repo + ":" + env.get("PYTHONPATH", "")

    _training_log = [f"[{datetime.now().strftime('%H:%M:%S')}] Training started"]
    _training_log.append(f"  Dataset: {dataset_name} | Epochs: {epochs} | Output: {output_name}")

    _training_process = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, env=env, cwd=abs_repo, bufsize=1
    )

    # Background thread to read output
    def _read_output():
        for line in _training_process.stdout:
            line = line.rstrip()
            if line:
                _training_log.append(line)
                # Keep last 200 lines
                if len(_training_log) > 200:
                    _training_log.pop(0)
        _training_log.append(f"[{datetime.now().strftime('%H:%M:%S')}] Training finished (code={_training_process.returncode})")

    threading.Thread(target=_read_output, daemon=True).start()
    return "Training started!", "\n".join(_training_log[-50:])


def stop_training():
    global _training_process
    if _training_process and _training_process.poll() is None:
        _training_process.terminate()
        _training_process.wait(timeout=10)
        _training_log.append(f"[{datetime.now().strftime('%H:%M:%S')}] Training stopped by user")
        return "Training stopped."
    return "No training running."


def get_training_log():
    return "\n".join(_training_log[-50:])


def get_loss_chart(model_name):
    if not model_name:
        return None
    model_dir = os.path.join(OUTPUT_DIR, model_name)
    data = parse_training_logs(model_dir)
    if not data:
        return None
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(data["steps"], data["losses"], linewidth=1.5)
    ax.set_xlabel("Step")
    ax.set_ylabel("Loss")
    ax.set_title(f"Training Loss — {model_name}")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Tab 3: Models & Comparison
# ---------------------------------------------------------------------------

_model_cache = {}


def _load_model(model_path, device):
    """Load and cache a VITS model."""
    from transformers import VitsModel, AutoTokenizer
    if model_path in _model_cache:
        return _model_cache[model_path]
    model = VitsModel.from_pretrained(model_path).to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    _model_cache[model_path] = (model, tokenizer)
    return model, tokenizer


def refresh_models():
    models = find_models()
    if not models:
        return "No models found.", gr.update(choices=[]), gr.update(choices=[])
    rows = []
    all_choices = ["base"]
    for m in models:
        status = "Ready" if m["ready"] else "No config.json"
        ckpts = ", ".join(m["checkpoints"][-5:]) if m["checkpoints"] else "none"
        rows.append(f"**{m['name']}** — {status} | Checkpoints: {ckpts}")
        if m["ready"]:
            all_choices.append(m["name"])
    return "\n\n".join(rows), gr.update(choices=all_choices), gr.update(choices=all_choices)


def generate_speech(model_name, text):
    if not model_name or not text:
        return None
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    if model_name == "base":
        model_path = LOCAL_BASE_MODEL
    else:
        model_path = os.path.join(OUTPUT_DIR, model_name)

    if not os.path.exists(os.path.join(model_path, "config.json")):
        return None

    model, tokenizer = _load_model(model_path, device)
    inputs = tokenizer(text, return_tensors="pt").to(device)
    with torch.no_grad():
        output = model(**inputs)
    waveform = output.waveform.squeeze().cpu().numpy()
    sr = model.config.sampling_rate
    return (sr, waveform)


def compare_models(model_a, model_b, text):
    if not text:
        return None, None, "Please enter text."
    audio_a = generate_speech(model_a, text)
    audio_b = generate_speech(model_b, text)
    return audio_a, audio_b, f"Generated with: **{model_a}** vs **{model_b}**"


# ---------------------------------------------------------------------------
# Tab 4: Evaluation
# ---------------------------------------------------------------------------

ISSUE_TAGS = [
    "robotic/metallic",
    "wrong pronunciation",
    "unnatural rhythm",
    "noise/artifacts",
    "too fast",
    "too slow",
    "monotone",
    "wrong language",
    "clipping/distortion",
    "other",
]


def submit_evaluation(model_name, text, tags, notes):
    if not model_name or not text:
        return "Please select a model and enter text."
    log = load_eval_log()
    entry = {
        "timestamp": datetime.now().isoformat(),
        "model": model_name,
        "text": text,
        "tags": tags,
        "notes": notes,
    }
    log.append(entry)
    save_eval_log(log)
    return f"Saved evaluation for **{model_name}** ({len(tags)} tags)"


def get_eval_history():
    log = load_eval_log()
    if not log:
        return "No evaluations yet."
    lines = []
    for e in reversed(log[-20:]):
        tags_str = ", ".join(e.get("tags", []))
        lines.append(
            f"**{e['model']}** ({e['timestamp'][:16]})\n"
            f"  Text: {e['text'][:60]}...\n"
            f"  Tags: {tags_str}\n"
            f"  Notes: {e.get('notes', '-')}"
        )
    return "\n\n---\n\n".join(lines)


def get_issue_summary():
    log = load_eval_log()
    if not log:
        return "No evaluations yet."
    from collections import Counter
    tag_counts = Counter()
    model_issues = {}
    for e in log:
        for t in e.get("tags", []):
            tag_counts[t] += 1
        model = e["model"]
        if model not in model_issues:
            model_issues[model] = 0
        model_issues[model] += len(e.get("tags", []))

    lines = ["### Issue Frequency\n"]
    for tag, count in tag_counts.most_common():
        lines.append(f"- **{tag}**: {count}")
    lines.append("\n### Issues by Model\n")
    for model, count in sorted(model_issues.items(), key=lambda x: -x[1]):
        lines.append(f"- **{model}**: {count} issues")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Build Gradio UI
# ---------------------------------------------------------------------------

def build_app():
    with gr.Blocks(
        title="Urdu TTS Fine-Tuning Dashboard",
        theme=gr.themes.Soft(),
        css=".rtl-text textarea { direction: rtl; font-size: 18px; }"
    ) as app:
        gr.Markdown("# Urdu TTS Fine-Tuning Dashboard")

        # ==== Tab 1: Datasets ====
        with gr.Tab("Datasets"):
            gr.Markdown("### Manage Datasets")
            dataset_list_md = gr.Markdown("Loading...")
            dataset_dropdown = gr.Dropdown(label="Select Dataset", choices=[])
            with gr.Row():
                btn_refresh_ds = gr.Button("Refresh", variant="secondary")
                btn_open_curator = gr.Button("Open Clip Curator", variant="primary")
            curator_status = gr.Markdown()

            btn_refresh_ds.click(refresh_datasets, outputs=[dataset_list_md, dataset_dropdown])
            btn_open_curator.click(open_clip_curator, inputs=[dataset_dropdown], outputs=[curator_status])

            gr.Markdown("---\n### Download New Dataset from YouTube")
            with gr.Row():
                url_input = gr.Textbox(label="YouTube URL", placeholder="https://www.youtube.com/watch?v=...")
                ds_name_input = gr.Textbox(label="Dataset Name", placeholder="urdu_dataset_v4")
            btn_download = gr.Button("Download & Process", variant="primary")
            download_log = gr.Textbox(label="Pipeline Log", lines=10, interactive=False)
            btn_download.click(
                download_new_dataset, inputs=[url_input, ds_name_input],
                outputs=[download_log]
            )

            gr.Markdown("---\n### Dataset Quality Evaluation")
            gr.Markdown("Checks SNR, clipping, loudness, reverb, and multi-speaker detection per clip.")
            with gr.Row():
                eval_snr_min = gr.Number(label="Min SNR (dB)", value=10.0)
            with gr.Row():
                btn_evaluate = gr.Button("Evaluate Quality", variant="secondary")
                btn_clean = gr.Button("Evaluate & Clean (removes bad clips, normalizes audio)", variant="primary")
            eval_output = gr.Textbox(label="Evaluation Log", lines=15, interactive=False)
            eval_chart = gr.Plot(label="Quality Metrics")

            btn_evaluate.click(
                evaluate_dataset, inputs=[dataset_dropdown, eval_snr_min],
                outputs=[eval_output, eval_chart]
            )
            btn_clean.click(
                clean_dataset, inputs=[dataset_dropdown, eval_snr_min],
                outputs=[eval_output]
            )

        # ==== Tab 2: Training ====
        with gr.Tab("Training"):
            gr.Markdown("### Training Configuration")

            defaults = get_training_defaults()
            ds_info = find_datasets()
            ds_choices = [d["name"] for d in ds_info]

            with gr.Row():
                train_dataset = gr.Dropdown(
                    label="Dataset", choices=ds_choices,
                    value=ds_choices[0] if ds_choices else None
                )
                train_output = gr.Textbox(label="Output Name", value="v3-finetuned")

            with gr.Row():
                train_epochs = gr.Number(label="Epochs", value=defaults.get("num_train_epochs", 30))
                train_batch = gr.Number(label="Batch Size", value=defaults.get("per_device_train_batch_size", 4))
                train_grad_accum = gr.Number(label="Grad Accumulation", value=defaults.get("gradient_accumulation_steps", 4))

            with gr.Row():
                train_lr = gr.Number(label="Learning Rate", value=defaults.get("learning_rate", 2e-4))
                train_warmup = gr.Number(label="Warmup Steps", value=defaults.get("warmup_steps", 20))
                train_save_steps = gr.Number(label="Save Steps", value=defaults.get("save_steps", 50))

            gr.Markdown("#### Loss Weights")
            with gr.Row():
                w_mel = gr.Number(label="Mel", value=defaults.get("weight_mel", 15.0))
                w_kl = gr.Number(label="KL", value=defaults.get("weight_kl", 1.5))
                w_disc = gr.Number(label="Discriminator", value=defaults.get("weight_disc", 3.0))

            with gr.Row():
                btn_start = gr.Button("Start Training", variant="primary")
                btn_stop = gr.Button("Stop Training", variant="stop")
            train_status = gr.Markdown()

            gr.Markdown("### Training Log")
            train_log_box = gr.Textbox(label="Live Log (last 50 lines)", lines=15, interactive=False)
            btn_refresh_log = gr.Button("Refresh Log")

            gr.Markdown("### Loss Chart")
            model_info = find_models()
            model_choices = [m["name"] for m in model_info]
            loss_model_dd = gr.Dropdown(label="Model", choices=model_choices)
            loss_chart = gr.Plot()
            btn_loss = gr.Button("Show Loss Chart")

            btn_start.click(
                start_training,
                inputs=[train_dataset, train_output, train_epochs, train_batch,
                        train_grad_accum, train_lr, train_warmup, w_mel, w_kl, w_disc,
                        train_save_steps],
                outputs=[train_status, train_log_box]
            )
            btn_stop.click(stop_training, outputs=[train_status])
            btn_refresh_log.click(get_training_log, outputs=[train_log_box])
            btn_loss.click(get_loss_chart, inputs=[loss_model_dd], outputs=[loss_chart])

        # ==== Tab 3: Models & Comparison ====
        with gr.Tab("Models & Compare"):
            gr.Markdown("### Available Models")
            models_md = gr.Markdown("Loading...")
            model_dd_a = gr.Dropdown(label="Model A", choices=[])
            model_dd_b = gr.Dropdown(label="Model B", choices=[])
            btn_refresh_models = gr.Button("Refresh Models")
            btn_refresh_models.click(
                refresh_models, outputs=[models_md, model_dd_a, model_dd_b]
            )

            gr.Markdown("### Generate & Compare")
            compare_text = gr.Textbox(
                label="Urdu Text",
                value="آج کا موسم بہت اچھا ہے اور دھوپ نکلی ہوئی ہے",
                elem_classes=["rtl-text"],
                rtl=True,
            )
            btn_compare = gr.Button("Generate Both", variant="primary")
            with gr.Row():
                audio_a = gr.Audio(label="Model A")
                audio_b = gr.Audio(label="Model B")
            compare_status = gr.Markdown()

            btn_compare.click(
                compare_models,
                inputs=[model_dd_a, model_dd_b, compare_text],
                outputs=[audio_a, audio_b, compare_status]
            )

            gr.Markdown("### Single Model Test")
            with gr.Row():
                single_model_dd = gr.Dropdown(label="Model", choices=[])
            btn_refresh_models.click(
                lambda: gr.update(choices=["base"] + [m["name"] for m in find_models() if m["ready"]]),
                outputs=[single_model_dd]
            )
            single_text = gr.Textbox(
                label="Urdu Text",
                value="پاکستان میں اردو سب سے زیادہ بولی جانے والی زبان ہے",
                rtl=True, elem_classes=["rtl-text"],
            )
            btn_single = gr.Button("Generate")
            single_audio = gr.Audio(label="Output")
            btn_single.click(
                generate_speech,
                inputs=[single_model_dd, single_text],
                outputs=[single_audio]
            )

        # ==== Tab 4: Evaluation ====
        with gr.Tab("Evaluation"):
            gr.Markdown("### Tag Issues & Track Quality")

            eval_model_dd = gr.Dropdown(
                label="Model",
                choices=["base"] + [m["name"] for m in find_models() if m["ready"]]
            )
            eval_text = gr.Textbox(
                label="Test Text (Urdu)", rtl=True, elem_classes=["rtl-text"],
                value="مصنوعی ذہانت کی مدد سے ہم بہت سے مسائل حل کر سکتے ہیں"
            )
            btn_eval_listen = gr.Button("Listen")
            eval_audio = gr.Audio(label="Preview")

            btn_eval_listen.click(
                generate_speech, inputs=[eval_model_dd, eval_text],
                outputs=[eval_audio]
            )

            eval_tags = gr.CheckboxGroup(label="Issue Tags", choices=ISSUE_TAGS)
            eval_notes = gr.Textbox(label="Notes", lines=2)
            btn_submit_eval = gr.Button("Submit Evaluation", variant="primary")
            eval_status = gr.Markdown()

            btn_submit_eval.click(
                submit_evaluation,
                inputs=[eval_model_dd, eval_text, eval_tags, eval_notes],
                outputs=[eval_status]
            )

            gr.Markdown("---\n### Issue Summary")
            issue_summary_md = gr.Markdown()
            btn_summary = gr.Button("Refresh Summary")
            btn_summary.click(get_issue_summary, outputs=[issue_summary_md])

            gr.Markdown("### Evaluation History")
            eval_history_md = gr.Markdown()
            btn_history = gr.Button("Refresh History")
            btn_history.click(get_eval_history, outputs=[eval_history_md])

        # Auto-load on startup
        app.load(refresh_datasets, outputs=[dataset_list_md, dataset_dropdown])
        app.load(refresh_models, outputs=[models_md, model_dd_a, model_dd_b])

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()

    app = build_app()
    app.launch(server_port=args.port, share=args.share)
