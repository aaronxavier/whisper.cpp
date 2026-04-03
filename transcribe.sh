#!/bin/bash

set -e

# ---------- CONFIG ----------
INPUT_FILE="$1"
LANGUAGE="de"
WHISPER_PATH="./build_ov/bin/whisper-cli"
MODEL_PATH="models/ggml-small.bin"
OUTPUT_DIR="./output"
THREADS=12
OPENVINO_DEVICE="GPU"
# ----------------------------

# Validate input
if [[ -z "$INPUT_FILE" ]]; then
    echo "Usage: $0 <audio_or_video_file>"
    exit 1
fi

# Extract base filename
BASENAME=$(basename "$INPUT_FILE" | sed 's/\.[^.]*$//')
WAV_FILE="${OUTPUT_DIR}/${BASENAME}.wav"
TRANSCRIPT_FILE="${OUTPUT_DIR}/${BASENAME}.txt"

# Ensure output directory exists
mkdir -p "$OUTPUT_DIR"

# Check GPU availability via OpenVINO and fall back to CPU if not found
# Note: LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu must be set in the conda env:
#   conda env config vars set LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu -n openvino
AVAILABLE_DEVICES=$(conda run -n openvino python -c \
    "import openvino as ov; print(','.join(ov.Core().available_devices))" 2>/dev/null | grep -v WARNING | grep -v overwriting | grep -E "^[A-Z]")

if echo "$AVAILABLE_DEVICES" | grep -q "GPU"; then
    echo "OpenVINO device: GPU (Intel iGPU)"
    OVED_FLAG="-oved GPU"
else
    echo "OpenVINO device: CPU (GPU not available, devices: ${AVAILABLE_DEVICES:-none})"
    OVED_FLAG="-oved CPU"
fi

# Extract audio and convert to 16kHz mono WAV (works for audio or video)
echo "Extracting and converting audio from '$INPUT_FILE'..."
ffmpeg -i "$INPUT_FILE" -vn -ar 16000 -ac 1 -c:a pcm_s16le "$WAV_FILE" -y

# Transcribe using Whisper
echo "Running Whisper transcription..."
conda run --no-capture-output -n openvino "$WHISPER_PATH" \
    -f "$WAV_FILE" \
    -m "$MODEL_PATH" \
    -l "$LANGUAGE" \
    -t "$THREADS" \
    $OVED_FLAG \
    -otxt \
    -of "${OUTPUT_DIR}/${BASENAME}"

echo "Transcription complete: $TRANSCRIPT_FILE"

# ChatGPT-ready prompt
echo -e "\nYou can now paste this into ChatGPT:"
echo "----------------------------------------"
echo "Please summarize the following German meeting transcript and translate the summary into English:"
echo ""
cat "$TRANSCRIPT_FILE"
echo "----------------------------------------"
