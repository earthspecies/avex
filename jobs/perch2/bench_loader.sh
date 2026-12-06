#!/usr/bin/env bash
# Loader-only throughput (scripts/perch2/bench_loader.py); RUNS = ";"-separated argument sets.
# e.g. sbatch --export=ALL,RUNS="CFG 600;CFG 600 num_workers=12" jobs/perch2/bench_loader.sh
#SBATCH --partition=h100-80
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-gpu=24
#SBATCH --mem=120G
#SBATCH --output="/home/%u/logs/%A_speed_loader.log"
#SBATCH --job-name="hc-speed-loader"
#SBATCH --qos=normal
#SBATCH --time=47:00:00
cd ~/avex
export PYTHONPYCACHEPREFIX=/scratch/$USER/pycache/$SLURM_JOB_ID
trap "rm -rf /scratch/$USER/pycache/$SLURM_JOB_ID /scratch/$USER/avex_batches/$SLURM_JOB_ID" EXIT
export AVEX_AUDIO_MIRROR=${AVEX_AUDIO_MIRROR-$HOME/esp-data-dev/perch2/audio_mirror}
TOK=$(curl -s -H 'Metadata-Flavor: Google' \
  http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token \
  | sed -E 's/.*"access_token":"([^"]+)".*/\1/')
export UV_KEYRING_PROVIDER=disabled
export UV_INDEX_ESP_PYPI_USERNAME=oauth2accesstoken
export UV_INDEX_ESP_PYPI_PASSWORD="$TOK"
uv sync --group project-dev --group gpu -q
PY=$(uv run --no-sync python -c 'import sys; print(sys.executable)')
uv pip install -q --python "$PY" --reinstall-package torch --reinstall-package torchvision --reinstall-package torchaudio \
    torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu126
source jobs/perch2/alp_data_branch_env.sh
IFS=';' read -ra R <<< "$RUNS"
for a in "${R[@]}"; do
  echo "===== $a"
  PYTHONUNBUFFERED=1 eval "timeout 1200 uv run --no-sync python scripts/perch2/bench_loader.py $a" 2>&1
done
