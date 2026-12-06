#!/usr/bin/env bash
# Call-type study, step 1: embed every own-species BirdCODE call of fast-mode cells
# (scripts/perch2/callclusters_embed.py):
#   sbatch --export=ALL,CELLS=w_96x500+s_384_x4 jobs/perch2/callclusters_embed.sh
#SBATCH --partition=h100-80
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-gpu=24
#SBATCH --mem=150G
#SBATCH --output="/home/%u/logs/%A_callclusters_embed.log"
#SBATCH --job-name="callclusters-embed"
#SBATCH --qos=normal
#SBATCH --time=47:00:00

cd ~/avex
export PYTHONPYCACHEPREFIX=/scratch/$USER/pycache/$SLURM_JOB_ID
export AVEX_AUDIO_MIRROR=${AVEX_AUDIO_MIRROR-$HOME/esp-data-dev/perch2/audio_mirror}
TOK=$(curl -s -H 'Metadata-Flavor: Google' \
  http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token \
  | sed -E 's/.*"access_token":"([^"]+)".*/\1/')
export UV_KEYRING_PROVIDER=disabled
export UV_INDEX_ESP_PYPI_USERNAME=oauth2accesstoken
export UV_INDEX_ESP_PYPI_PASSWORD="$TOK"
uv sync --group project-dev --group gpu
PY=$(uv run --no-sync python -c 'import sys; print(sys.executable)')
if [[ "$(hostname)" == *h100* ]]; then
  # H100 driver supports CUDA 12.x only; the locked torch wheel is the CUDA 13 build.
  uv pip install --python "$PY" --reinstall-package torch --reinstall-package torchvision --reinstall-package torchaudio \
      torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu126
fi
source jobs/perch2/alp_data_branch_env.sh

# optional WINDOW_CELLS: also run the window-level fineclusters_embed.py on these cells first (same GPU job)
if [[ -n "${WINDOW_CELLS:-}" ]]; then
  srun uv run --no-sync python scripts/perch2/fineclusters_embed.py ${WINDOW_CELLS//+/ }
fi
srun uv run --no-sync python scripts/perch2/callclusters_embed.py ${CELLS//+/ }
