#!/usr/bin/env bash
# ModelScope PAI-DSW (24GB NVIDIA GPU) one-click isolated setup script for MedVision-Align.
# STRICT ISOLATION: Everything stays inside /mnt/workspace/MedVision-Align.
# Never touches any sibling directories (e.g., Ling / 灵码 projects).

set -euo pipefail

WORK_ROOT="/mnt/workspace/MedVision-Align"
echo "[1/4] Checking GPU & target directory: ${WORK_ROOT}"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader || true

mkdir -p "${WORK_ROOT}"
cd "${WORK_ROOT}"

echo "[2/4] Installing core dependencies (pinned qwen-vl-utils==0.0.10 for ms-swift compatibility)"
pip install -U pip
pip install \
  "ms-swift>=3.5.0" \
  "bitsandbytes>=0.45.0" \
  "qwen-vl-utils==0.0.10" \
  "faiss-cpu>=1.8.0" \
  "jsonschema>=4.21.0" \
  "opencv-python-headless>=4.9.0" \
  "Pillow>=10.0.0" \
  "PyYAML>=6.0" \
  "pytest>=8.0.0" \
  "modelscope>=1.18.0"

echo "[3/4] Optional: check vLLM availability for fast batch inference"
python -c "import vllm; print('vLLM version:', vllm.__version__)" || echo "[NOTE] vLLM not preinstalled; you can run 'pip install vllm' or use --backend hf_local."

echo "[4/4] Verifying MedVision-Align unit tests"
python -m pytest -v

echo ""
echo "[READY] MedVision-Align is installed in ${WORK_ROOT}."
echo "Next steps:"
echo "  1. Generate full_3600 dataset (DINOv2 + zero-leakage gate):"
echo "     python scripts/run_dedup_audit.py --samples 3600 --out-dir data/full_3600 --allow-hf-download"
echo "  2. Download Qwen2.5-VL-7B-Instruct from ModelScope internal hub:"
echo "     modelscope download --model Qwen/Qwen2.5-VL-7B-Instruct --local_dir /mnt/workspace/MedVision-Align/models/Qwen2.5-VL-7B-Instruct"
echo "  3. Dry-run Group D QLoRA command before launching:"
echo "     python scripts/run_train_qlora.py --exp D_qlora_r16 --data-dir data/full_3600 --model-path /mnt/workspace/MedVision-Align/models/Qwen2.5-VL-7B-Instruct --dry-run"
