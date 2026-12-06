#!/usr/bin/env bash
# XenoMAE pseudolabels, step 1: manifest of the xeno-canto / inaturalist TRAINING recordings (CPU, metadata only).
#   sbatch jobs/perch2/xenomae_pseudolabels_manifest.sh
#SBATCH --partition=t4
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --output="/home/%u/logs/%A_xm_pseudo_manifest.log"
#SBATCH --job-name="xmpl-manifest"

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
srun uv run --no-sync python scripts/perch2/xenomae_pseudolabels.py manifest
