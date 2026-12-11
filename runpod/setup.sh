#!/usr/bin/env bash
# One-time setup on a RunPod pod. Run from anywhere:  bash runpod/setup.sh
# Everything (repo, model weights, datasets, logs) lives on the network volume at /workspace, so it survives a pod
# being stopped or replaced. Optional: FAST_KERNELS=1 bash runpod/setup.sh  (see RUNPOD.md, "Speed").
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HOME="${HF_HOME:-/workspace/hf_cache}"
MODEL="${MODEL:-Qwen/Qwen3.5-4B}"

echo "== GPU"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || { echo "No GPU visible"; exit 1; }

echo "== Python packages"
python -c "import sys, torch; print('python', sys.version.split()[0], '| torch', torch.__version__, '| cuda', torch.cuda.is_available())"
if ! python -c "import transformers.models.qwen3_5" 2>/dev/null; then
  echo "transformers has no Qwen3.5 support yet: upgrading transformers"
  pip install -q -U transformers
fi
pip install -q -U "datasets>=4" matplotlib numpy
if [[ "${FAST_KERNELS:-0}" == "1" ]]; then
  echo "Installing flash-linear-attention (fast Qwen3.5 linear-attention kernels)"
  pip install -q -U flash-linear-attention || echo "WARNING: flash-linear-attention failed to install; continuing without it"
fi
python -c "import transformers, datasets; print('transformers', transformers.__version__, '| datasets', datasets.__version__)"

echo "== Downloading $MODEL and GSM8K into $HF_HOME (first time only)"
python - "$MODEL" <<'EOF'
import sys
from huggingface_hub import snapshot_download
from datasets import load_dataset
print("model at", snapshot_download(sys.argv[1]))
print("gsm8k:", {s: len(load_dataset("openai/gsm8k", "main", split=s)) for s in ("train", "test")})
EOF

echo "== Logic tests (CPU, seconds)"
PYTHONPATH=src python tests/test_sms.py

echo
echo "Setup done. Next:  tmux new -s egg   then   bash runpod/run.sh smoke"
