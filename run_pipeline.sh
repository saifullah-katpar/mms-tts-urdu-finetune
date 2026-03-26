#!/bin/bash
# Complete MMS TTS Fine-Tuning Pipeline for Urdu
# Target: macOS Apple M1 Pro, 16GB RAM
set -e

YOUTUBE_URL="https://www.youtube.com/watch?v=NoGlaj28v0o&list=PLj9RvQjzFpbMkLFDljOE01Piruni1nIDG&index=2"

echo "============================================"
echo " MMS TTS Urdu Fine-Tuning Pipeline"
echo " YouTube: $YOUTUBE_URL"
echo "============================================"

# Step 1: Environment Setup
echo ""
echo ">>> STEP 1: Environment Setup"
if [ ! -d "venv" ]; then
    python3 -m venv venv
fi
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
export PATH="/opt/homebrew/bin:$PATH"
echo "  Python: $(python --version)"
echo "  Torch:  $(python -c 'import torch; print(torch.__version__)')"
echo "  MPS:    $(python -c 'import torch; print(torch.backends.mps.is_available())')"

# Step 2: Download & Preprocess
echo ""
echo ">>> STEP 2: Download & Preprocess Audio"
python 01_download_and_preprocess.py --url "$YOUTUBE_URL"

# Steps 3-4: Segment & Filter
echo ""
echo ">>> STEPS 3-4: VAD Segmentation & Filtering"
python 02_segment_and_filter.py

# Steps 5-6: Transcribe & Quality Filter
echo ""
echo ">>> STEPS 5-6: Whisper Transcription & Quality Filter"
python 03_transcribe.py

# Step 7: Verify Dataset
echo ""
echo ">>> STEP 7: Verify Dataset"
python 04_verify_dataset.py

# Step 8: Convert Checkpoint
echo ""
echo ">>> STEP 8: Setup Training (clone repo + convert checkpoint)"
python 05_setup_training.py

# Steps 9-10: Train
echo ""
echo ">>> STEPS 9-10: Fine-Tuning"
python 06_train.py

# Step 11: Test
echo ""
echo ">>> STEP 11: Test Fine-Tuned Model"
python 07_test_model.py

echo ""
echo "============================================"
echo " Pipeline Complete!"
echo "============================================"
echo "Test outputs: ./test_outputs/"
echo "Model: ./output/urdu-mms-finetuned/"
