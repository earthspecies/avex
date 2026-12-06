#!/usr/bin/env bash
# Perch-2.0-style multi-head training (smoke). Submit: sbatch jobs/perch2/train_perch2_multihead_smoke.sh
#SBATCH --partition=a100-40
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-gpu=16
#SBATCH --mem=200G
#SBATCH --output="/home/%u/logs/%A_perch2_smoke.log"
#SBATCH --job-name="perch2-smoke"
#SBATCH --qos=normal
#SBATCH --time=47:00:00

cd ~/avex
TOK=$(curl -s -H 'Metadata-Flavor: Google' \
  http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token \
  | sed -E 's/.*"access_token":"([^"]+)".*/\1/')
export UV_KEYRING_PROVIDER=disabled
export UV_INDEX_ESP_PYPI_USERNAME=oauth2accesstoken
export UV_INDEX_ESP_PYPI_PASSWORD="$TOK"
uv sync --group project-dev --group gpu

srun uv run avex train \
    --config configs/run_configs/perch2/perch2_multihead_smoke.yml
