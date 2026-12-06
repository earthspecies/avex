#!/usr/bin/env bash
# Fast-feedback EVAL ONLY for existing run directories (space-separated in RUNS). Usage:
#   sbatch --export=ALL,RUNS="./runs/perch2/fastmode_pow_pseudo ./runs/perch2/fastmode_pow_baseline_bce" jobs/perch2/fastmode_eval.sh
#SBATCH --partition=h100-80
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-gpu=24
#SBATCH --mem=120G
#SBATCH --output="/home/%u/logs/%A_perch2_fasteval.log"
#SBATCH --job-name="perch2-fasteval"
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

# CKPTS: space-separated checkpoint file names to score in each run (default: final_model.pt).
for OUT in ${RUNS}; do
  for CK in ${CKPTS:-final_model.pt}; do
    echo "FASTMODE eval-only output_dir=$OUT checkpoint=$CK start=$(date +%s)"
    srun uv run --no-sync python scripts/perch2/eval_fastmode.py "$OUT" "$CK"
    echo "FASTMODE eval_done=$(date +%s)"
  done
done
