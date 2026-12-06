#!/usr/bin/env bash
# sbatch jobs/perch2/check_gcs_checkpointing.sh   (CPU; checks direct-to-GCS checkpointing)
#SBATCH --partition=t4
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=1:00:00
#SBATCH --output="/home/%u/logs/%j_gcs_ckpt_check.log"
#SBATCH --job-name="perch2-gcsckpt"
#SBATCH --qos=normal
cd ~/avex
export PYTHONPYCACHEPREFIX=/scratch/$USER/pycache/$SLURM_JOB_ID
source jobs/perch2/gcs_local_cache_env.sh
trap 'rm -rf "$CLOUDPATHLIB_LOCAL_CACHE_DIR" "$ESP_CACHE_HOME" /scratch/$USER/pycache/$SLURM_JOB_ID' EXIT
TOK=$(curl -s -H 'Metadata-Flavor: Google' \
  http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token \
  | sed -E 's/.*"access_token":"([^"]+)".*/\1/')
export UV_KEYRING_PROVIDER=disabled UV_INDEX_ESP_PYPI_USERNAME=oauth2accesstoken UV_INDEX_ESP_PYPI_PASSWORD="$TOK"
uv sync --group project-dev
source jobs/perch2/alp_data_branch_env.sh
uv run --no-sync python scripts/perch2/check_gcs_checkpointing.py gs://foundation-models/perch2-recreation
