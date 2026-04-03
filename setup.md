# whisper.cpp — Intel iGPU Setup (OpenVINO)

Runs whisper.cpp with the encoder offloaded to an Intel integrated GPU via OpenVINO, giving ~1.5–2× speedup on the encode step compared to plain CPU.

**Tested on:** Ubuntu 22.04, Intel Iris Xe (Tiger Lake / Alder Lake)

---

## Quick start

```bash
bash setup.sh [model]
# model: tiny, base, small (default), medium, large-v3
```

Then transcribe:

```bash
./transcribe.sh <audio_file>
```

---

## What the script does

### 1. System packages

Installs Intel GPU runtime libraries:

```bash
sudo apt install intel-opencl-icd libze1 libze-intel-gpu1 intel-gpu-tools
```

| Package | Purpose |
|---|---|
| `intel-opencl-icd` | OpenCL driver for Intel GPU |
| `libze1` | Level Zero loader |
| `libze-intel-gpu1` | Level Zero Intel GPU driver |
| `intel-gpu-tools` | `intel_gpu_top` monitoring tool |

### 2. User groups

Adds your user to `render` and `video` groups for GPU device access:

```bash
sudo usermod -aG render,video $USER
```

**Log out and back in after this step.**

### 3. Level Zero registry

The `libze-intel-gpu1` package doesn't auto-register itself, so the Level Zero loader can't find the driver. The script creates the registry file:

```
/etc/level-zero/gpu.json
```

This is the root cause of OpenVINO showing only `['CPU']` on a fresh install.

### 4. Conda environment

Creates an `openvino` conda env and fixes two issues:

```bash
conda create -n openvino python=3.13
pip install openvino==2025.1.0

# Fix 1: conda ships an old libstdc++ missing GLIBCXX_3.4.30
#         required by the Intel GPU driver
conda install libstdcxx-ng -c conda-forge

# Fix 2: conda run resets LD_LIBRARY_PATH, hiding system Level Zero libs
conda env config vars set LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu -n openvino
```

### 5. Model conversion

Converts the whisper encoder to OpenVINO IR format (`.xml` + `.bin`):

```bash
conda run -n openvino python models/convert-whisper-to-openvino.py --model small
```

Output: `models/ggml-small-encoder-openvino.xml` + `.bin`

Requires `openai-whisper` and `torch` (CPU-only) for the conversion step only.

### 6. Build

```bash
cmake -B build_ov \
    -DWHISPER_OPENVINO=1 \
    -DOpenVINO_DIR="<conda_env>/lib/python3.x/site-packages/openvino/cmake" \
    -DCMAKE_CXX_FLAGS="-D_GLIBCXX_USE_CXX11_ABI=0"

cmake --build build_ov --config Release -j$(nproc)
```

The `-D_GLIBCXX_USE_CXX11_ABI=0` flag is required because OpenVINO 2025.x is distributed as a binary compiled with GCC 10 (Red Hat), which uses the old C++ ABI. Without this flag, `whisper-cli` crashes at runtime with `free(): invalid pointer`.

---

## How it works

OpenVINO only accelerates the **encoder** — the most expensive part of transcription. The rest (mel filterbank, decoder, beam search) still runs on CPU. This is normal; you'll always see some CPU activity alongside GPU usage.

```
Audio → mel filterbank (CPU) → encoder (iGPU via OpenVINO) → decoder (CPU) → text
```

The encoder model is compiled for your specific GPU on first run, which takes 1–2 minutes. Subsequent runs use the cached compiled model from `models/ggml-*-encoder-openvino-cache/`.

---

## Monitoring

```bash
intel_gpu_top        # real-time GPU engine utilization
watch -n2 'wc -l output/<file>.txt'  # watch transcription progress
```

---

## Troubleshooting

**GPU not visible (`['CPU']` only)**

Run through this checklist in order:

1. Are you in the `render` group in the current session? Run `groups`. If not, log out/in.
2. Does `/etc/level-zero/gpu.json` exist with the correct path?
3. Does `conda env config vars list -n openvino` show `LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu`?
4. Is `libstdcxx-ng` installed? Run `conda list -n openvino | grep libstdcxx`

**`free(): invalid pointer` crash**

The build is missing `-D_GLIBCXX_USE_CXX11_ABI=0`. Rebuild with the flag (setup.sh handles this).

**`whisper-cli` not linked against OpenVINO**

Verify with `ldd build_ov/bin/whisper-cli | grep openvino`. If empty, cmake didn't find OpenVINO — check that the conda env exists and the path to `openvino/cmake` is correct.
