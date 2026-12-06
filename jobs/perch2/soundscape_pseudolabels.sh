#!/usr/bin/env bash
# Pseudolabel soundscapes with an ensemble of fast-mode models (scripts/perch2/build_soundscape_pseudolabels.py).
#   sbatch --export=ALL,NAME=dart_holdout_ens8,TEACHERS="runs/perch2/fast/base_s42 ...",SS_SUBSET=holdout jobs/perch2/soundscape_pseudolabels.sh
#SBATCH --partition=h100-80
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-gpu=24
#SBATCH --mem=120G
#SBATCH --output="/home/%u/logs/%A_perch2_sspl.log"
#SBATCH --job-name="perch2-sspl"
#SBATCH --qos=normal
#SBATCH --time=47:00:00

cd ~/avex
# Per-job bytecode cache: right after an edit NFS can still report the old mtime, and Python
# then runs the stale .pyc from the shared __pycache__ (this mixed old and new code in one job).
export PYTHONPYCACHEPREFIX=/scratch/$USER/pycache/$SLURM_JOB_ID
# NFS mirror of the fast-mode audio: the validation clips are read from it when present.
export AVEX_AUDIO_MIRROR=${AVEX_AUDIO_MIRROR-$HOME/esp-data-dev/perch2/audio_mirror}
CONFIG=${CONFIG:-configs/run_configs/perch2/fastmode_pow_baseline.yml}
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

srun uv run --no-sync python scripts/perch2/build_soundscape_pseudolabels.py "$NAME" $TEACHERS
