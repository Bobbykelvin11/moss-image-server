#!/usr/bin/env bash
# Moss Studio server: one-line setup for a Vast.ai / RunPod GPU (RTX 3090 / 4090 / 5090, 24 GB+).
#   curl -sL https://raw.githubusercontent.com/Bobbykelvin11/moss-image-server/main/run_vast.sh | bash
# Optional: MOSS_TOKEN=mysecret  HF_TOKEN=hf_xxx (only if Hugging Face rate-limits you)
# Needs: ~60 GB free disk, a PyTorch (CUDA 12.x) template image.
set -e
cd "${MOSS_DIR:-$HOME}"
[ -d moss-image-server ] || git clone --depth 1 https://github.com/Bobbykelvin11/moss-image-server.git
cd moss-image-server
python3 -m pip install -q --upgrade pip
python3 - <<'PY' || python3 -m pip install -q "torch>=2.9" torchvision
import sys, torch
sys.exit(0 if tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2]) >= (2, 9) else 1)
PY
python3 -m pip install -q -r requirements.txt
export HF_HOME="${HF_HOME:-$PWD/hf-cache}"
exec python3 server/start.py
