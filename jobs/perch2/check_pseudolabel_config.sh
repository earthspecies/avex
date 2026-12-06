#!/usr/bin/env bash
# Sanity check of pseudolabel data configs (scripts/perch2/check_pseudolabel_config.py): builds the train set as
# training does and draws a few pseudolabel-guided batches. CPU only (runs on the A100 node for its RAM, no GPU).
#   sbatch --export=ALL,CFGS="configs/data_configs/perch2/a.yml configs/data_configs/perch2/b.yml" jobs/perch2/check_pseudolabel_config.sh
#SBATCH --partition=a100-40
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=150G
#SBATCH --output="/home/%u/logs/%A_check_pseudo_cfg.log"
#SBATCH --job-name="check-pseudo-cfg"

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
srun uv run --no-sync python scripts/perch2/check_pseudolabel_config.py ${RUNCFG:-configs/run_configs/perch2/perch2_multihead_recipe_xmae.yml} $CFGS
