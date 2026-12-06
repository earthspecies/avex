#!/usr/bin/env bash
# Call-type study, step 2 (CPU): per-species clustering of the call embeddings written by
# callclusters_embed.sh (scripts/perch2/callclusters_cluster.py).
#   sbatch --export=ALL,CELLS=w_96x500+s_384_x4 jobs/perch2/callclusters_cluster.sh
#SBATCH --partition=cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=40G
#SBATCH --output="/home/%u/logs/%A_callclusters_cluster.log"
#SBATCH --job-name="callclusters-cluster"

cd ~/avex
export PYTHONPYCACHEPREFIX=/scratch/$USER/pycache/$SLURM_JOB_ID
export OMP_NUM_THREADS=16
TOK=$(curl -s -H 'Metadata-Flavor: Google' \
  http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token \
  | sed -E 's/.*"access_token":"([^"]+)".*/\1/')
export UV_KEYRING_PROVIDER=disabled
export UV_INDEX_ESP_PYPI_USERNAME=oauth2accesstoken
export UV_INDEX_ESP_PYPI_PASSWORD="$TOK"
uv sync --group project-dev
srun uv run --no-sync python scripts/perch2/callclusters_cluster.py ${CELLS//+/ }
