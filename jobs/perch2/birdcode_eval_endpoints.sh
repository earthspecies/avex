#!/usr/bin/env bash
# BirdCODE on our fast-mode endpoints: step 1 scores the cached eval windows (sound-event-detection env), step 2
# maps labels and computes eval_fastmode's metrics + the XenoMAE threshold calibration (avex env).
#   sbatch jobs/perch2/birdcode_eval_endpoints.sh
# A100 partition: cancel as soon as another user has a job on a100-40.
#SBATCH --partition=a100-40
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-gpu=12
#SBATCH --mem=120G
#SBATCH --output="/home/%u/logs/%A_birdcode_eval.log"
#SBATCH --job-name="bc-eval"

export PYTHONPYCACHEPREFIX=/scratch/$USER/pycache/$SLURM_JOB_ID
export HF_HOME=/scratch/$USER/hf
SC=${SC:-/scratch/$USER/birdcode_eval_scores}
SETS="pow_test5s dartmouth_dev giant_otters heldout_species beans_zero_unseen rep_bearded_capuchin_cap300 rep_duponts_lark_calls_cap300 rep_monk_parakeet_cap300 rep_plains_zebra_cap300 rep_rana_sierrae_cap300 birdset_nbp_test5s_max40000 birdset_hsn_test5s_max40000 birdset_pow_test5s_max40000 birdset_per_test5s_max40000 birdset_nes_test5s_max40000 birdset_sne_test5s_max40000 birdset_uhh_test5s_max40000 birdset_ssw_test5s_max40000"
set -e
cd ~/sound-event-detection
export UV_PROJECT_ENVIRONMENT=/scratch/$USER/venvs/sed_$SLURM_JOB_ID
uv sync --frozen --no-default-groups --group gpu
uv run --frozen --no-sync python ~/avex/scripts/perch2/birdcode_eval_scores.py "$SC" $SETS
cd ~/avex
export UV_PROJECT_ENVIRONMENT=/scratch/$USER/venvs/avex_$SLURM_JOB_ID
TOK=$(curl -s -H 'Metadata-Flavor: Google' \
  http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token \
  | sed -E 's/.*"access_token":"([^"]+)".*/\1/')
export UV_KEYRING_PROVIDER=disabled
export UV_INDEX_ESP_PYPI_USERNAME=oauth2accesstoken
export UV_INDEX_ESP_PYPI_PASSWORD="$TOK"
uv sync --group project-dev --group gpu
uv run --no-sync python scripts/perch2/birdcode_eval_endpoints.py "$SC" runs/perch2/multihead_recipe_xmae/2026-11-28_04-26-57 \
  runs/perch2/multihead_recipe_xmae/2026-11-28_04-26-57/final_model.pt runs/perch2/multihead_recipe_xmae/2026-11-27_21-59-38/checkpoint_epoch_020.pt
echo "BC EVAL done=$(date +%s)"
