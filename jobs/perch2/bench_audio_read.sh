#!/usr/bin/env bash
# Benchmark full-file vs crop-on-read audio loading on the H100 node (CPU only).
#SBATCH --partition=h100-80
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --output="/home/%u/logs/%A_perch2_bench_read.log"
#SBATCH --job-name="perch2-bench-read"
#SBATCH --qos=normal
#SBATCH --time=47:00:00

cd ~/avex
TOK=$(curl -s -H 'Metadata-Flavor: Google' \
  http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token \
  | sed -E 's/.*"access_token":"([^"]+)".*/\1/')
export UV_KEYRING_PROVIDER=disabled
export UV_INDEX_ESP_PYPI_USERNAME=oauth2accesstoken
export UV_INDEX_ESP_PYPI_PASSWORD="$TOK"
uv sync --group project-dev
source jobs/perch2/alp_data_branch_env.sh
srun uv run --no-sync python scripts/perch2/bench_audio_read.py 60
