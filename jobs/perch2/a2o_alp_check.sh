#!/usr/bin/env bash
# Upload the A2O tables to gs://esp-data-ingestion/a2o_doohan/ and check the alp-data module loads.
# Uses its own venv on node scratch (the shared ~/avex/.venv is not touched).
#SBATCH --partition=cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=1:00:00
#SBATCH --job-name=a2o-alp-check
#SBATCH --output=/home/%u/logs/%j_a2o_alp_check.log
set -u
GS=gs://esp-data-ingestion/a2o_doohan
NFS=~/esp-data-dev/perch2/eval_data/a2o_doohan
export UV_PROJECT_ENVIRONMENT=/scratch/$USER/a2o_check_venv_$SLURM_JOB_ID
export PYTHONPYCACHEPREFIX=/scratch/$USER/pycache/$SLURM_JOB_ID
trap 'rm -rf "$UV_PROJECT_ENVIRONMENT" /scratch/$USER/pycache/$SLURM_JOB_ID' EXIT
gsutil -q cp "$NFS"/test.csv "$NFS"/test_5s.csv "$NFS"/species_labels.csv "$GS/" || { echo "A2O upload FAILED"; exit 1; }
gsutil -q cp "$NFS"/a2o_eval_manifest.json "$NFS"/test.csv "$NFS"/test_5s.csv "$NFS"/species_labels.csv "$GS/metadata/"
gsutil ls -l "$GS/"
cd ~/avex
TOK=$(curl -s -H 'Metadata-Flavor: Google' \
  http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token \
  | sed -E 's/.*"access_token":"([^"]+)".*/\1/')
export UV_KEYRING_PROVIDER=disabled UV_INDEX_ESP_PYPI_USERNAME=oauth2accesstoken UV_INDEX_ESP_PYPI_PASSWORD="$TOK"
uv sync -q --group project-dev || exit 1
source jobs/perch2/alp_data_branch_env.sh
uv run --no-sync python scripts/perch2/a2o/check_a2o_alp.py
echo "A2O_CHECK_END rc=$?"
