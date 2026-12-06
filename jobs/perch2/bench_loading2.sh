#!/usr/bin/env bash
# Loading + GPU-ceiling benchmark on one H100 (alp-data branch david-nlm-alp).
#SBATCH --partition=h100-80
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-gpu=24
#SBATCH --mem=100G
#SBATCH --output="/home/%u/logs/%A_perch2_bench2.log"
#SBATCH --job-name="perch2-bench2"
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
PY=$(uv run --no-sync python -c 'import sys; print(sys.executable)')
uv pip install --python "$PY" --reinstall-package torch --reinstall-package torchvision --reinstall-package torchaudio \
    torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu126
source jobs/perch2/alp_data_branch_env.sh
srun uv run --no-sync python scripts/perch2/bench_loading2.py 240
