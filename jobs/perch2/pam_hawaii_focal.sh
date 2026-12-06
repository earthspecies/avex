#!/usr/bin/env bash
# Hawaii focal-target arms (scripts/perch2/pam_hawaii_focal.py), CPU on t4.
#   sbatch --export=ALL,STEP=checklist jobs/perch2/pam_hawaii_focal.sh
#   sbatch --export=ALL,STEP=check,CONFIG=configs/run_configs/perch2/pam/pam_ft_hawaii_focal_pam.yml jobs/perch2/pam_hawaii_focal.sh
#SBATCH --partition=t4
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --output="/home/%u/logs/%A_pam_focal.log"
#SBATCH --job-name="pam-focal"
set -e
export PYTHONPYCACHEPREFIX=/scratch/$USER/pycache/$SLURM_JOB_ID
if [ "$STEP" = checklist ]; then
  export UV_PROJECT_ENVIRONMENT=/scratch/$USER/venvs/sed_$SLURM_JOB_ID
  trap 'rm -rf /scratch/$USER/pycache/$SLURM_JOB_ID $UV_PROJECT_ENVIRONMENT' EXIT
  cd ~/sound-event-detection && uv sync --frozen --no-default-groups --python 3.12
  cd ~/avex && "$UV_PROJECT_ENVIRONMENT/bin/python" scripts/perch2/pam_hawaii_focal.py checklist
else
  cd ~/avex
  source jobs/perch2/gcs_local_cache_env.sh
  export UV_PROJECT_ENVIRONMENT=/scratch/$USER/venvs/avex_focal_$SLURM_JOB_ID
  trap 'rm -rf /scratch/$USER/pycache/$SLURM_JOB_ID $UV_PROJECT_ENVIRONMENT "$CLOUDPATHLIB_LOCAL_CACHE_DIR" "$ESP_CACHE_HOME" "$WANDB_DIR"' EXIT
  TOK=$(curl -s -H 'Metadata-Flavor: Google' \
    http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token \
    | sed -E 's/.*"access_token":"([^"]+)".*/\1/')
  export UV_KEYRING_PROVIDER=disabled UV_INDEX_ESP_PYPI_USERNAME=oauth2accesstoken UV_INDEX_ESP_PYPI_PASSWORD="$TOK"
  uv sync --group project-dev
  source jobs/perch2/alp_data_branch_env.sh
  "$PY" scripts/perch2/pam_hawaii_focal.py check "$CONFIG"
fi
