"""
Clip Curator - Web interface for reviewing, selecting, editing, and
creating audio clips for TTS dataset curation.

Usage:
    python clip_curator.py --data-dir urdu_dataset_v2
    python clip_curator.py --data-dir urdu_dataset --port 5001

Opens at http://localhost:5000
"""

import argparse
import os
import json
import shutil
import pandas as pd
import soundfile as sf
import numpy as np
from flask import Flask, render_template_string, request, jsonify, send_file

app = Flask(__name__)

# Globals set by CLI args
DATA_DIR = ""
TRAIN_DIR = ""
METADATA_PATH = ""
EXPORT_DIR = ""
TARGET_SR = 22050

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Clip Curator</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; background: #0f1117; color: #e1e1e6; padding: 20px; }
  h1 { margin-bottom: 8px; color: #fff; }
  .stats { color: #888; margin-bottom: 20px; font-size: 14px; }
  .toolbar { display: flex; gap: 10px; margin-bottom: 20px; flex-wrap: wrap; align-items: center; }
  .toolbar button, .toolbar select { padding: 8px 16px; border: 1px solid #333; border-radius: 6px; background: #1a1b26; color: #e1e1e6; cursor: pointer; font-size: 14px; }
  .toolbar button:hover { background: #2a2b3d; }
  .toolbar button.primary { background: #3b82f6; border-color: #3b82f6; color: #fff; }
  .toolbar button.primary:hover { background: #2563eb; }
  .toolbar button.danger { background: #ef4444; border-color: #ef4444; color: #fff; }
  .toolbar input[type="text"] { padding: 8px 12px; border: 1px solid #333; border-radius: 6px; background: #1a1b26; color: #e1e1e6; width: 250px; font-size: 14px; }
  .clip-grid { display: flex; flex-direction: column; gap: 8px; }
  .clip-card { display: grid; grid-template-columns: 40px 1fr 300px 120px; gap: 12px; align-items: center; padding: 12px 16px; background: #1a1b26; border: 1px solid #2a2b3d; border-radius: 8px; transition: all 0.15s; }
  .clip-card:hover { border-color: #3b82f6; }
  .clip-card.selected { border-color: #22c55e; background: #1a2b1a; }
  .clip-card.excluded { opacity: 0.4; border-color: #ef4444; }
  .clip-card input[type="checkbox"] { width: 20px; height: 20px; cursor: pointer; accent-color: #22c55e; }
  .clip-info { display: flex; flex-direction: column; gap: 4px; }
  .clip-name { font-size: 13px; color: #888; font-family: monospace; }
  .clip-transcription { font-size: 15px; direction: rtl; text-align: right; padding: 6px 8px; background: #12131a; border: 1px solid #2a2b3d; border-radius: 4px; min-height: 36px; line-height: 1.6; }
  .clip-transcription:focus { border-color: #3b82f6; outline: none; }
  .clip-audio { width: 100%; }
  .clip-duration { font-size: 13px; color: #888; text-align: center; }
  .new-clip-section { margin-top: 30px; padding: 20px; background: #1a1b26; border: 1px solid #2a2b3d; border-radius: 8px; }
  .new-clip-section h2 { margin-bottom: 16px; font-size: 18px; }
  .form-row { display: flex; gap: 12px; align-items: center; margin-bottom: 12px; flex-wrap: wrap; }
  .form-row label { width: 100px; font-size: 14px; color: #888; }
  .form-row input, .form-row textarea { padding: 8px 12px; border: 1px solid #333; border-radius: 6px; background: #12131a; color: #e1e1e6; font-size: 14px; }
  .form-row input[type="number"] { width: 120px; }
  .form-row textarea { width: 400px; height: 60px; direction: rtl; text-align: right; font-size: 15px; }
  .waveform-container { width: 100%; height: 80px; background: #12131a; border-radius: 6px; margin: 12px 0; position: relative; cursor: crosshair; }
  .waveform-container canvas { width: 100%; height: 100%; }
  .selection-overlay { position: absolute; top: 0; height: 100%; background: rgba(59, 130, 246, 0.25); border-left: 2px solid #3b82f6; border-right: 2px solid #3b82f6; pointer-events: none; }
  .toast { position: fixed; bottom: 20px; right: 20px; padding: 12px 24px; background: #22c55e; color: #fff; border-radius: 8px; font-size: 14px; display: none; z-index: 100; }
  .toast.error { background: #ef4444; }
  .count-badge { background: #3b82f6; color: #fff; padding: 2px 10px; border-radius: 12px; font-size: 13px; }
  audio { height: 36px; }
  audio::-webkit-media-controls-panel { background: #12131a; }
</style>
</head>
<body>

<h1>Clip Curator</h1>
<div class="stats">
  Dataset: <strong>{{ data_dir }}</strong> |
  Total: <strong>{{ total }}</strong> clips |
  Selected: <strong><span id="selectedCount">{{ total }}</span></strong> |
  Duration: <strong>{{ total_duration }}</strong>
</div>

<div class="toolbar">
  <button class="primary" onclick="selectAll()">Select All</button>
  <button onclick="selectNone()">Select None</button>
  <button onclick="invertSelection()">Invert</button>
  <input type="text" id="searchBox" placeholder="Search transcriptions..." oninput="filterClips()">
  <select id="sortBy" onchange="sortClips()">
    <option value="name">Sort: Name</option>
    <option value="duration">Sort: Duration</option>
    <option value="length">Sort: Text Length</option>
  </select>
  <span>|</span>
  <button class="primary" onclick="exportDataset()">Export Selected</button>
  <button class="danger" onclick="deleteExcluded()">Delete Excluded</button>
</div>

<div class="clip-grid" id="clipGrid">
{% for clip in clips %}
  <div class="clip-card selected" data-idx="{{ loop.index0 }}" data-name="{{ clip.file_name }}" data-duration="{{ clip.duration }}">
    <input type="checkbox" checked onchange="toggleClip(this)">
    <div class="clip-info">
      <div class="clip-name">{{ clip.file_name }} ({{ clip.duration }}s)</div>
      <div class="clip-transcription" contenteditable="true"
           data-original="{{ clip.transcription }}"
           onblur="updateTranscription(this, '{{ clip.file_name }}')">{{ clip.transcription }}</div>
    </div>
    <audio controls preload="none" class="clip-audio">
      <source src="/audio/{{ clip.file_name }}" type="audio/wav">
    </audio>
    <div class="clip-duration">
      <button onclick="splitClip('{{ clip.file_name }}', {{ clip.duration }})" title="Split this clip">Split</button>
    </div>
  </div>
{% endfor %}
</div>

<!-- New Clip from Source Audio -->
<div class="new-clip-section">
  <h2>Create New Clip</h2>
  <p style="color:#888; margin-bottom:16px; font-size:14px;">
    Cut a new clip from the source audio file. Specify start/end times in seconds.
  </p>
  <div class="form-row">
    <label>Source Audio:</label>
    <select id="sourceAudio" style="padding:8px 12px; border:1px solid #333; border-radius:6px; background:#12131a; color:#e1e1e6;">
      {% for src in source_audios %}
      <option value="{{ src }}">{{ src }}</option>
      {% endfor %}
    </select>
  </div>
  <div class="form-row">
    <label>Start (s):</label>
    <input type="number" id="newStart" step="0.1" value="0" min="0">
    <label>End (s):</label>
    <input type="number" id="newEnd" step="0.1" value="5" min="0">
    <button onclick="previewNewClip()">Preview</button>
  </div>
  <div class="form-row">
    <label>Transcription:</label>
    <textarea id="newTranscription" placeholder="Enter Urdu transcription..."></textarea>
  </div>
  <div id="previewPlayer" style="margin: 12px 0;"></div>
  <button class="primary" onclick="createNewClip()">Add Clip to Dataset</button>
</div>

<div class="toast" id="toast"></div>

<script>
function showToast(msg, isError) {
  const t = document.getElementById('toast');
  t.textContent = msg;
  t.className = 'toast' + (isError ? ' error' : '');
  t.style.display = 'block';
  setTimeout(() => t.style.display = 'none', 3000);
}

function updateSelectedCount() {
  const checked = document.querySelectorAll('.clip-card input[type="checkbox"]:checked').length;
  document.getElementById('selectedCount').textContent = checked;
}

function toggleClip(cb) {
  const card = cb.closest('.clip-card');
  if (cb.checked) {
    card.classList.add('selected');
    card.classList.remove('excluded');
  } else {
    card.classList.remove('selected');
    card.classList.add('excluded');
  }
  updateSelectedCount();
}

function selectAll() {
  document.querySelectorAll('.clip-card').forEach(c => {
    if (c.style.display !== 'none') {
      c.querySelector('input[type="checkbox"]').checked = true;
      c.classList.add('selected');
      c.classList.remove('excluded');
    }
  });
  updateSelectedCount();
}

function selectNone() {
  document.querySelectorAll('.clip-card').forEach(c => {
    c.querySelector('input[type="checkbox"]').checked = false;
    c.classList.remove('selected');
    c.classList.add('excluded');
  });
  updateSelectedCount();
}

function invertSelection() {
  document.querySelectorAll('.clip-card').forEach(c => {
    if (c.style.display === 'none') return;
    const cb = c.querySelector('input[type="checkbox"]');
    cb.checked = !cb.checked;
    toggleClip(cb);
  });
}

function filterClips() {
  const q = document.getElementById('searchBox').value.toLowerCase();
  document.querySelectorAll('.clip-card').forEach(c => {
    const text = c.querySelector('.clip-transcription').textContent.toLowerCase();
    const name = c.dataset.name.toLowerCase();
    c.style.display = (text.includes(q) || name.includes(q)) ? '' : 'none';
  });
}

function sortClips() {
  const by = document.getElementById('sortBy').value;
  const grid = document.getElementById('clipGrid');
  const cards = Array.from(grid.children);
  cards.sort((a, b) => {
    if (by === 'duration') return parseFloat(a.dataset.duration) - parseFloat(b.dataset.duration);
    if (by === 'length') {
      const la = a.querySelector('.clip-transcription').textContent.length;
      const lb = b.querySelector('.clip-transcription').textContent.length;
      return la - lb;
    }
    return a.dataset.name.localeCompare(b.dataset.name);
  });
  cards.forEach(c => grid.appendChild(c));
}

function updateTranscription(el, fileName) {
  const newText = el.textContent.trim();
  if (newText === el.dataset.original) return;
  fetch('/api/update_transcription', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({file_name: fileName, transcription: newText})
  }).then(r => r.json()).then(d => {
    if (d.ok) { el.dataset.original = newText; showToast('Transcription updated'); }
    else showToast('Error: ' + d.error, true);
  });
}

function exportDataset() {
  const selected = [];
  document.querySelectorAll('.clip-card').forEach(c => {
    if (c.querySelector('input[type="checkbox"]').checked) {
      selected.push({
        file_name: c.dataset.name,
        transcription: c.querySelector('.clip-transcription').textContent.trim()
      });
    }
  });
  fetch('/api/export', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({clips: selected})
  }).then(r => r.json()).then(d => {
    if (d.ok) showToast('Exported ' + d.count + ' clips to ' + d.path);
    else showToast('Error: ' + d.error, true);
  });
}

function deleteExcluded() {
  const excluded = [];
  document.querySelectorAll('.clip-card').forEach(c => {
    if (!c.querySelector('input[type="checkbox"]').checked) {
      excluded.push(c.dataset.name);
    }
  });
  if (excluded.length === 0) { showToast('Nothing to delete'); return; }
  if (!confirm('Delete ' + excluded.length + ' excluded clips permanently?')) return;
  fetch('/api/delete', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({clips: excluded})
  }).then(r => r.json()).then(d => {
    if (d.ok) {
      excluded.forEach(name => {
        const card = document.querySelector(`.clip-card[data-name="${name}"]`);
        if (card) card.remove();
      });
      showToast('Deleted ' + d.count + ' clips');
      updateSelectedCount();
    } else showToast('Error: ' + d.error, true);
  });
}

function splitClip(fileName, duration) {
  const mid = (duration / 2).toFixed(1);
  const splitAt = prompt('Split at time (seconds):', mid);
  if (!splitAt) return;
  fetch('/api/split', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({file_name: fileName, split_at: parseFloat(splitAt)})
  }).then(r => r.json()).then(d => {
    if (d.ok) { showToast('Split into 2 clips. Refreshing...'); setTimeout(() => location.reload(), 1000); }
    else showToast('Error: ' + d.error, true);
  });
}

function previewNewClip() {
  const src = document.getElementById('sourceAudio').value;
  const start = document.getElementById('newStart').value;
  const end = document.getElementById('newEnd').value;
  document.getElementById('previewPlayer').innerHTML =
    '<audio controls autoplay><source src="/api/preview?source=' + encodeURIComponent(src) +
    '&start=' + start + '&end=' + end + '" type="audio/wav"></audio>';
}

function createNewClip() {
  const data = {
    source: document.getElementById('sourceAudio').value,
    start: parseFloat(document.getElementById('newStart').value),
    end: parseFloat(document.getElementById('newEnd').value),
    transcription: document.getElementById('newTranscription').value.trim()
  };
  if (!data.transcription) { showToast('Enter a transcription first', true); return; }
  fetch('/api/create_clip', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(data)
  }).then(r => r.json()).then(d => {
    if (d.ok) { showToast('Created ' + d.file_name + '. Refreshing...'); setTimeout(() => location.reload(), 1000); }
    else showToast('Error: ' + d.error, true);
  });
}
</script>
</body>
</html>
"""


def load_clips():
    """Load clips from metadata.csv with duration info."""
    df = pd.read_csv(METADATA_PATH)
    clips = []
    for _, row in df.iterrows():
        fname = row["file_name"]
        audio_path = os.path.join(DATA_DIR, fname)
        duration = 0
        if os.path.exists(audio_path):
            info = sf.info(audio_path)
            duration = round(info.duration, 1)
        clips.append({
            "file_name": fname,
            "transcription": row["transcription"],
            "duration": duration,
        })
    return clips


def find_source_audios():
    """Find full-length source audio files for creating new clips."""
    sources = []
    for d in ["raw_audio", "raw_audio_v2", "subtitle_dataset"]:
        if os.path.isdir(d):
            for f in os.listdir(d):
                if f.endswith(".wav") and ("22k" in f or "mono" in f):
                    sources.append(os.path.join(d, f))
    return sources


@app.route("/")
def index():
    clips = load_clips()
    total_dur = sum(c["duration"] for c in clips)
    minutes = int(total_dur // 60)
    seconds = int(total_dur % 60)
    source_audios = find_source_audios()
    return render_template_string(
        HTML_TEMPLATE,
        clips=clips,
        data_dir=DATA_DIR,
        total=len(clips),
        total_duration=f"{minutes}m {seconds}s",
        source_audios=source_audios,
    )


@app.route("/audio/<path:filename>")
def serve_audio(filename):
    return send_file(os.path.join(DATA_DIR, filename), mimetype="audio/wav")


@app.route("/api/update_transcription", methods=["POST"])
def api_update_transcription():
    data = request.json
    df = pd.read_csv(METADATA_PATH)
    mask = df["file_name"] == data["file_name"]
    if mask.sum() == 0:
        return jsonify({"ok": False, "error": "Clip not found"})
    df.loc[mask, "transcription"] = data["transcription"]
    df.to_csv(METADATA_PATH, index=False)
    return jsonify({"ok": True})


@app.route("/api/export", methods=["POST"])
def api_export():
    data = request.json
    os.makedirs(EXPORT_DIR, exist_ok=True)
    export_train = os.path.join(EXPORT_DIR, "train")
    os.makedirs(export_train, exist_ok=True)

    rows = []
    for clip in data["clips"]:
        src = os.path.join(DATA_DIR, clip["file_name"])
        dst = os.path.join(EXPORT_DIR, clip["file_name"])
        if os.path.exists(src):
            shutil.copy2(src, dst)
        rows.append({"file_name": clip["file_name"], "transcription": clip["transcription"]})

    df = pd.DataFrame(rows)
    export_meta = os.path.join(EXPORT_DIR, "metadata.csv")
    df.to_csv(export_meta, index=False)
    return jsonify({"ok": True, "count": len(rows), "path": EXPORT_DIR})


@app.route("/api/delete", methods=["POST"])
def api_delete():
    data = request.json
    df = pd.read_csv(METADATA_PATH)
    count = 0
    for name in data["clips"]:
        audio_path = os.path.join(DATA_DIR, name)
        if os.path.exists(audio_path):
            os.remove(audio_path)
            count += 1
        df = df[df["file_name"] != name]
    df.to_csv(METADATA_PATH, index=False)
    return jsonify({"ok": True, "count": count})


@app.route("/api/split", methods=["POST"])
def api_split():
    data = request.json
    file_name = data["file_name"]
    split_at = data["split_at"]

    audio_path = os.path.join(DATA_DIR, file_name)
    if not os.path.exists(audio_path):
        return jsonify({"ok": False, "error": "File not found"})

    audio, sr = sf.read(audio_path)
    split_sample = int(split_at * sr)

    if split_sample <= 0 or split_sample >= len(audio):
        return jsonify({"ok": False, "error": "Invalid split point"})

    part1 = audio[:split_sample]
    part2 = audio[split_sample:]

    # Generate new filenames
    base = os.path.splitext(os.path.basename(file_name))[0]
    dir_prefix = os.path.dirname(file_name)
    name1 = os.path.join(dir_prefix, f"{base}_a.wav")
    name2 = os.path.join(dir_prefix, f"{base}_b.wav")

    sf.write(os.path.join(DATA_DIR, name1), part1, sr)
    sf.write(os.path.join(DATA_DIR, name2), part2, sr)

    # Update metadata
    df = pd.read_csv(METADATA_PATH)
    orig_row = df[df["file_name"] == file_name]
    if len(orig_row) > 0:
        orig_text = orig_row.iloc[0]["transcription"]
        # Remove original, add two new entries
        df = df[df["file_name"] != file_name]
        new_rows = pd.DataFrame([
            {"file_name": name1, "transcription": orig_text},
            {"file_name": name2, "transcription": "(edit transcription)"},
        ])
        df = pd.concat([df, new_rows], ignore_index=True)
        df.to_csv(METADATA_PATH, index=False)

    # Remove original file
    os.remove(audio_path)

    return jsonify({"ok": True, "part1": name1, "part2": name2})


@app.route("/api/preview")
def api_preview():
    source = request.args.get("source")
    start = float(request.args.get("start", 0))
    end = float(request.args.get("end", 5))

    audio, sr = sf.read(source)
    clip = audio[int(start * sr):int(end * sr)]

    import tempfile
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    sf.write(tmp.name, clip, sr)
    return send_file(tmp.name, mimetype="audio/wav")


@app.route("/api/create_clip", methods=["POST"])
def api_create_clip():
    data = request.json
    source = data["source"]
    start = data["start"]
    end = data["end"]
    transcription = data["transcription"]

    if not os.path.exists(source):
        return jsonify({"ok": False, "error": "Source audio not found"})

    audio, sr = sf.read(source)
    clip = audio[int(start * sr):int(end * sr)]

    if len(clip) < sr * 0.5:
        return jsonify({"ok": False, "error": "Clip too short"})

    # Resample if needed
    if sr != TARGET_SR:
        import librosa
        clip = librosa.resample(clip.astype(np.float32), orig_sr=sr, target_sr=TARGET_SR)
        sr = TARGET_SR

    # Find next available filename
    existing = set(os.listdir(os.path.join(DATA_DIR, "train")))
    idx = len(existing)
    while f"clip_{idx:05d}.wav" in existing:
        idx += 1
    fname = f"clip_{idx:05d}.wav"
    file_name = f"train/{fname}"

    out_path = os.path.join(DATA_DIR, file_name)
    sf.write(out_path, clip, sr)

    # Append to metadata
    df = pd.read_csv(METADATA_PATH)
    new_row = pd.DataFrame([{"file_name": file_name, "transcription": transcription}])
    df = pd.concat([df, new_row], ignore_index=True)
    df.to_csv(METADATA_PATH, index=False)

    return jsonify({"ok": True, "file_name": file_name})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Clip Curator - Dataset curation UI")
    parser.add_argument("--data-dir", default="urdu_dataset_v2", help="Dataset directory")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()

    DATA_DIR = args.data_dir
    TRAIN_DIR = os.path.join(DATA_DIR, "train")
    METADATA_PATH = os.path.join(DATA_DIR, "metadata.csv")
    EXPORT_DIR = os.path.join(DATA_DIR + "_curated")

    if not os.path.exists(METADATA_PATH):
        print(f"ERROR: {METADATA_PATH} not found")
        exit(1)

    print(f"Clip Curator")
    print(f"  Dataset: {DATA_DIR}")
    print(f"  Export:  {EXPORT_DIR}")
    print(f"  URL:     http://{args.host}:{args.port}")
    print()

    app.run(host=args.host, port=args.port, debug=True)
