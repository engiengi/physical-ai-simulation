#!/usr/bin/env bash
# Shared H200 server; isolated DreamZero environment. Does not provision cloud resources.
set -euo pipefail
cd "$(dirname "$0")/.."
WAM_ROOT="$PWD"
test "$(uname -m)" = x86_64
. /etc/os-release
[[ "$ID" == ubuntu && ( "$VERSION_ID" == 22.04 || "$VERSION_ID" == 24.04 ) ]] || { echo 'Use Ubuntu 22.04/24.04'; exit 1; }
WAM_GPU_NAMES="$(nvidia-smi --query-gpu=name --format=csv,noheader)"
[[ "$WAM_GPU_NAMES" == *H200* ]] || { echo 'This course setup uses one H200 GPU'; exit 1; }
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
WAM_REQUIRED_BYTES=250000000000
if [[ -f checkpoints/DreamZero-DROID/lab_download_manifest.json ]]; then
  # The main checkpoint can exist before Wan/text/image auxiliary downloads.
  WAM_REQUIRED_BYTES=150000000000
fi
test "$(df --output=avail -B1 . | tail -1)" -gt "$WAM_REQUIRED_BYTES"

mkdir -p outputs/runs/D4_runtime .cache/pip .cache/uv .cache/uv-python
export PIP_CACHE_DIR="$WAM_ROOT/.cache/pip"
export UV_CACHE_DIR="$WAM_ROOT/.cache/uv"
export UV_PYTHON_INSTALL_DIR="$WAM_ROOT/.cache/uv-python"
sudo -n apt-get update
sudo -n apt-get install -y git rsync curl ffmpeg python3-venv python3-dev build-essential libgl1 libglib2.0-0
bash scripts/install_dreamzero_toolkit.sh
export CUDA_HOME=/usr/local/cuda-12.9
export PATH="$CUDA_HOME/bin:$PATH"
bash scripts/install_common.sh
.venv_lab/bin/python -m pip install uv==0.12.11
.venv_lab/bin/python src/wam/setup/manage.py dreamzero --clone-only --execute
download_checkpoint() {
  # Public HF traffic can receive transient 429/5xx errors; reuse partial files.
  for WAM_ATTEMPT in 1 2 3; do
    if .venv_lab/bin/python src/wam/setup/download_models.py dreamzero \
      --revision 96ad344138c66e82536422432ad742f015784942 --skip-tensorrt --execute \
      > "outputs/runs/D4_runtime/checkpoint_download_${WAM_ATTEMPT}.log" 2>&1; then
      return 0
    fi
    if test "$WAM_ATTEMPT" -lt 3; then sleep 30; fi
  done
  return 1
}
download_checkpoint &
WAM_DOWNLOAD_PID=$!
if [[ ! -x .venv_dreamzero/bin/python ]]; then
  .venv_lab/bin/uv venv --seed --python 3.11.16 .venv_dreamzero
fi
.venv_dreamzero/bin/python src/wam/setup/install_dreamzero_h100.py --execute
wait "$WAM_DOWNLOAD_PID"
# The upstream loader also reads Wan components before applying DreamZero weights.
# Populate its normal HF cache during installation, rather than on the first exercise.
.venv_dreamzero/bin/python - <<'PY'
import json
from pathlib import Path
from huggingface_hub import hf_hub_download

repo = "Wan-AI/Wan2.1-I2V-14B-480P"
index = Path(hf_hub_download(repo, "diffusion_pytorch_model.safetensors.index.json"))
revision = index.parent.name
files = sorted(set(json.loads(index.read_text())["weight_map"].values()) | {
    "models_t5_umt5-xxl-enc-bf16.pth",
    "models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth",
    "Wan2.1_VAE.pth",
})
for name in files:
    hf_hub_download(repo, name, revision=revision)
tokenizer_repo = "google/umt5-xxl"
tokenizer_config = Path(hf_hub_download(tokenizer_repo, "tokenizer_config.json"))
tokenizer_revision = tokenizer_config.parent.name
for name in ("tokenizer.json", "spiece.model", "special_tokens_map.json"):
    hf_hub_download(tokenizer_repo, name, revision=tokenizer_revision)
Path("outputs/runs/D4_runtime/auxiliary_download.json").write_text(json.dumps({
    "repo_id": repo, "revision": revision, "files": [index.name, *files],
    "tokenizer_repo_id": tokenizer_repo, "tokenizer_revision": tokenizer_revision,
}, indent=2) + "\n")
PY
if ! git -C external/dreamzero apply --reverse --check "$WAM_ROOT/scripts/dreamzero_loopback.patch" 2>/dev/null; then
  git -C external/dreamzero apply --check "$WAM_ROOT/scripts/dreamzero_loopback.patch"
  git -C external/dreamzero apply "$WAM_ROOT/scripts/dreamzero_loopback.patch"
fi
.venv_dreamzero/bin/python -c 'import torch, flash_attn; print(torch.__version__, torch.cuda.device_count(), flash_attn.__version__)'
.venv_dreamzero/bin/python -m torch.distributed.run --standalone --nproc_per_node=1 \
  src/wam/setup/check_dreamzero_collectives.py
printf '%s\n' 'D4_BOOTSTRAP_PASSED'
