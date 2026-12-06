#!/usr/bin/env bash
# Linear-probe on BEANS for n226 + 3 baselines. Single task (no cross-task shm
# contention). Auth to the private esp-pypi index via the node's attached SA token.

#SBATCH --partition=h100-80
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-gpu=16
#SBATCH --output="/home/%u/logs/%A.log"
#SBATCH --job-name="n226-probe-beans"
#SBATCH --qos=naturelm
#SBATCH --exclude=slurm-8x-h100-1,slurm-8x-h100-2

cd ~/avex
TOK=$(curl -s -H 'Metadata-Flavor: Google' \
  http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token \
  | sed -E 's/.*"access_token":"([^"]+)".*/\1/')
export UV_KEYRING_PROVIDER=disabled
export UV_INDEX_ESP_PYPI_USERNAME=oauth2accesstoken
export UV_INDEX_ESP_PYPI_PASSWORD="$TOK"
echo "GAR token length: ${#TOK}"
uv sync --group project-dev --group gpu

srun uv run avex evaluate --config configs/evaluation_configs/probe_beans_n226.yml
