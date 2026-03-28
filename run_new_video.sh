#!/bin/bash
# Pipeline for new video: download, segment, transcribe, train (quick test first)
# Usage:
#   bash run_new_video.sh                    # full pipeline + 5 epoch test
#   bash run_new_video.sh --skip-download    # skip download if already done

set -e
export PATH="/opt/homebrew/bin:$PATH"

YOUTUBE_URL="https://www.youtube.com/watch?v=y2fTEgMjcfk"
AUDIO_DIR="raw_audio_v2"
DATASET_DIR="urdu_dataset_v2"

echo "=================================================="
echo " NEW VIDEO PIPELINE"
echo "=================================================="

if [[ "$1" != "--skip-download" ]]; then
    # Step 1: Download & preprocess
    echo ""
    echo "[1/5] Downloading and preprocessing audio..."
    python 01_download_and_preprocess.py --url "$YOUTUBE_URL" --output-dir "$AUDIO_DIR"
fi

# Step 2: Segment with VAD
echo ""
echo "[2/5] Segmenting with VAD..."
python 02_segment_and_filter.py --input "$AUDIO_DIR/podcast_22k_mono.wav" --output "$DATASET_DIR/train"

# Step 3: Transcribe with Whisper
echo ""
echo "[3/5] Transcribing with Whisper..."
python 03_transcribe.py --clip-dir "$DATASET_DIR/train" --metadata "$DATASET_DIR/metadata.csv"

# Step 4: Verify dataset
echo ""
echo "[4/6] Verifying dataset..."
python 04_verify_dataset.py --data-dir "$DATASET_DIR"

# Step 5: Evaluate & clean dataset quality
echo ""
echo "[5/6] Evaluating dataset quality (SNR, loudness, clipping, reverb)..."
python 05_evaluate_dataset.py --data-dir "$DATASET_DIR" --clean

# Step 6: Quick test training (5 epochs)
echo ""
echo "[6/6] Quick test training (5 epochs)..."
python 09_train_subtitle.py --dataset "$DATASET_DIR" --epochs 5

echo ""
echo "=================================================="
echo " PIPELINE COMPLETE"
echo "=================================================="
echo "Dataset: $DATASET_DIR"
echo "To run full training: python 09_train_subtitle.py --dataset $DATASET_DIR --full"
