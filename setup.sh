#!/bin/bash
# whisper.cpp + OpenVINO iGPU setup script
# Tested on: Ubuntu 22.04, Intel Iris Xe (Tiger Lake / Alder Lake)
# Usage: bash setup.sh [model]
#   model: tiny, base, small (default), medium, large-v3
#         append .en for English-only variants (e.g. base.en)

set -e

MODEL=${1:-small}
CONDA_ENV="openvino"
BUILD_DIR="build_ov"

echo "=== whisper.cpp OpenVINO iGPU Setup ==="
echo "Model: $MODEL"
echo ""

# ---------- helpers ----------
require() { command -v "$1" &>/dev/null || { echo "ERROR: $1 not found. Install it first."; exit 1; }; }
section() { echo ""; echo "--- $1 ---"; }

# ---------- 1. check prerequisites ----------
section "Checking prerequisites"
require conda
require cmake
require git
require ffmpeg
require gcc

# ---------- 2. system packages ----------
section "Installing Intel GPU system packages"
sudo apt-get update -qq
sudo apt-get install -y \
    intel-opencl-icd \
    libze1 \
    libze-intel-gpu1 \
    intel-gpu-tools

# ---------- 3. user groups ----------
section "Configuring user groups"
if ! groups "$USER" | grep -q "render"; then
    sudo usermod -aG render "$USER"
    echo "Added $USER to 'render' group"
fi
if ! groups "$USER" | grep -q "video"; then
    sudo usermod -aG video "$USER"
    echo "Added $USER to 'video' group"
fi
echo "Groups: $(groups $USER)"
echo "NOTE: If render/video were just added, log out and back in before running transcriptions."

# ---------- 4. level zero registry ----------
section "Setting up Level Zero GPU driver registry"
sudo mkdir -p /etc/level-zero
sudo python3 -c "
import json
d={'file_format_version':'1.0.0','ICD':{'library_path':'/usr/lib/x86_64-linux-gnu/libze_intel_gpu.so.1'}}
open('/etc/level-zero/gpu.json','w').write(json.dumps(d,indent=2))
"
echo "Created /etc/level-zero/gpu.json"

# ---------- 5. conda environment ----------
section "Setting up conda environment: $CONDA_ENV"
if conda env list | grep -q "^$CONDA_ENV "; then
    echo "Conda env '$CONDA_ENV' already exists, updating..."
else
    conda create -y -n "$CONDA_ENV" python=3.13
fi

# Install runtime dependencies
conda run -n "$CONDA_ENV" pip install -q "openvino==2025.1.0"

# Fix libstdc++ (conda's version is too old for Intel GPU driver)
conda install -y -n "$CONDA_ENV" libstdcxx-ng -c conda-forge -q

# Make Level Zero system libs visible inside conda env
conda env config vars set LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu -n "$CONDA_ENV"

echo "Conda env ready."

# ---------- 6. verify GPU visibility ----------
section "Verifying GPU visibility"
DEVICES=$(conda run -n "$CONDA_ENV" python -c \
    "import openvino as ov; print(','.join(ov.Core().available_devices))" 2>/dev/null | tail -1)
echo "Available OpenVINO devices: $DEVICES"
if echo "$DEVICES" | grep -q "GPU"; then
    echo "Intel iGPU detected successfully."
else
    echo "WARNING: GPU not visible. You may need to log out/in for group changes to take effect, then re-run."
fi

# ---------- 7. convert model to OpenVINO IR ----------
section "Converting whisper $MODEL encoder to OpenVINO IR format"
if [ -f "models/ggml-${MODEL}-encoder-openvino.xml" ]; then
    echo "OpenVINO model already exists: models/ggml-${MODEL}-encoder-openvino.xml"
else
    # Install conversion dependencies (openai-whisper + torch)
    conda run -n "$CONDA_ENV" pip install -q openai-whisper torch --index-url https://download.pytorch.org/whl/cpu
    conda run -n "$CONDA_ENV" python models/convert-whisper-to-openvino.py --model "$MODEL"
    echo "Model converted: models/ggml-${MODEL}-encoder-openvino.xml"
fi

# ---------- 8. download ggml model ----------
section "Downloading ggml model: $MODEL"
if [ ! -f "models/ggml-${MODEL}.bin" ]; then
    bash models/download-ggml-model.sh "$MODEL"
else
    echo "Model already exists: models/ggml-${MODEL}.bin"
fi

# ---------- 9. build whisper.cpp with OpenVINO ----------
section "Building whisper.cpp with OpenVINO support"
OPENVINO_CMAKE=$(conda run -n "$CONDA_ENV" python -c \
    "import openvino, os; print(os.path.join(os.path.dirname(openvino.__file__),'cmake'))" 2>/dev/null | tail -1)
echo "OpenVINO cmake dir: $OPENVINO_CMAKE"

cmake -B "$BUILD_DIR" \
    -DWHISPER_OPENVINO=1 \
    -DOpenVINO_DIR="$OPENVINO_CMAKE" \
    -DCMAKE_CXX_FLAGS="-D_GLIBCXX_USE_CXX11_ABI=0"

cmake --build "$BUILD_DIR" --config Release -j"$(nproc)"
echo "Built: $BUILD_DIR/bin/whisper-cli"

# ---------- 10. verify build ----------
section "Verifying build"
if ldd "$BUILD_DIR/bin/whisper-cli" | grep -q openvino; then
    echo "OpenVINO linked: OK"
else
    echo "WARNING: whisper-cli does not appear to be linked against OpenVINO."
fi

echo ""
echo "=== Setup complete ==="
echo ""
echo "Run a transcription:"
echo "  ./transcribe.sh <audio_file>"
echo ""
echo "Monitor GPU usage while transcribing:"
echo "  intel_gpu_top"
