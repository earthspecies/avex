#!/usr/bin/env bash
# Print xeno_canto_strong selection-table columns (scripts/perch2/inspect_xc_strong.py).
#SBATCH --partition=cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output="/home/%u/logs/%A_inspect_xc_strong.log"
#SBATCH --job-name="inspect-xcstrong"

cd ~/avex
export PYTHONPYCACHEPREFIX=/scratch/$USER/pycache/$SLURM_JOB_ID
TOK=$(curl -s -H 'Metadata-Flavor: Google' \
  http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token \
  | sed -E 's/.*"access_token":"([^"]+)".*/\1/')
export UV_KEYRING_PROVIDER=disabled
export UV_INDEX_ESP_PYPI_USERNAME=oauth2accesstoken
export UV_INDEX_ESP_PYPI_PASSWORD="$TOK"
uv sync --group project-dev
source jobs/perch2/alp_data_branch_env.sh
srun uv run --no-sync python scripts/perch2/inspect_xc_strong.py
