#!/usr/bin/env bash
# Embedding-space comparison, distilled B3 vs Perch 2.0 (scripts/perch2/embed_space_compare.py). CPU job.
#   sbatch jobs/perch2/embed_space_compare.sh
#   sbatch --export=ALL,B3_RUN=gs://.../<run>/<ts>,B3_CKPT=final_model.pt jobs/perch2/embed_space_compare.sh
#SBATCH --partition=cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output="/home/%u/logs/%A_embed_compare.log"
#SBATCH --job-name="embed-compare"

cd ~/avex
export PYTHONPYCACHEPREFIX=/scratch/$USER/pycache/$SLURM_JOB_ID
trap 'rm -rf /scratch/$USER/pycache/$SLURM_JOB_ID /scratch/$USER/embed_compare_$SLURM_JOB_ID' EXIT
TOK=$(curl -s -H 'Metadata-Flavor: Google' \
  http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token \
  | sed -E 's/.*"access_token":"([^"]+)".*/\1/')
export UV_KEYRING_PROVIDER=disabled
export UV_INDEX_ESP_PYPI_USERNAME=oauth2accesstoken
export UV_INDEX_ESP_PYPI_PASSWORD="$TOK"
uv sync --group project-dev
source jobs/perch2/alp_data_branch_env.sh
srun uv run --no-sync python scripts/perch2/${SCRIPT:-embed_space_compare.py}
