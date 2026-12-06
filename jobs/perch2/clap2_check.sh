#!/usr/bin/env bash
# CLAP2 multi-head backbone: parity with OpenCLIP on real audio + training-step benchmark vs B3 / XenoMAE.
#   sbatch [--export=ALL,CHECK_ARGS="parity bench sizes=small,large"] jobs/perch2/clap2_check.sh
#SBATCH --partition=h100-80
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-gpu=24
#SBATCH --mem=120G
#SBATCH --output="/home/%u/logs/%j_clap2_check.log"
#SBATCH --job-name="clap2-check"
#SBATCH --qos=normal
#SBATCH --time=02:00:00

cd ~/avex
export PYTHONPYCACHEPREFIX=/scratch/$USER/pycache/$SLURM_JOB_ID
trap 'rm -rf /scratch/$USER/pycache/$SLURM_JOB_ID' EXIT
TOK=$(curl -s -H 'Metadata-Flavor: Google' \
  http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token \
  | sed -E 's/.*"access_token":"([^"]+)".*/\1/')
export UV_KEYRING_PROVIDER=disabled
export UV_INDEX_ESP_PYPI_USERNAME=oauth2accesstoken
export UV_INDEX_ESP_PYPI_PASSWORD="$TOK"
uv sync --group project-dev --group gpu
PY=$(uv run --no-sync python -c 'import sys; print(sys.executable)')
case "$PY" in /scratch/*) ;; *) echo "refusing to pip-install outside a node-local job venv"; exit 1 ;; esac
if [[ "$(hostname)" == *h100* ]]; then
  uv pip install --python "$PY" --reinstall-package torch --reinstall-package torchvision --reinstall-package torchaudio \
      torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu126
fi
TORCH_NOW=$("$PY" -c 'import torch; print(torch.__version__.split("+")[0])')
uv pip install --python "$PY" 'open_clip_torch>=4.2.1' "torch==$TORCH_NOW"
"$PY" -c 'import torch, timm, open_clip; print("torch", torch.__version__, "timm", timm.__version__, "open_clip", open_clip.__version__, "cuda", torch.cuda.is_available())'
source jobs/perch2/alp_data_branch_env.sh
# shellcheck disable=SC2086
srun uv run --no-sync python scripts/perch2/check_clap2_backbone.py ${CHECK_ARGS:-parity bench}
