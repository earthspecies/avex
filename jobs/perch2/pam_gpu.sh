#!/usr/bin/env bash
# PAM pipeline GPU steps (scripts/perch2/pam_pipeline.py), one A100. The checkpoint run dir (final_model.pt,
# config.yml, multihead_label_maps.json) is copied once to node-local /scratch.
#   infer : for k in 0 1; do sbatch --export=ALL,ARGS="infer upper_waiakea $k 2" jobs/perch2/pam_gpu.sh; done
#   calib : sbatch --export=ALL,ARGS=calib jobs/perch2/pam_gpu.sh   (BirdCODE class list from the sound-event-detection env)
# A100 partition: cancel as soon as another user has a job on a100-40.
#SBATCH --partition=a100-40
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-gpu=12
#SBATCH --mem=80G
#SBATCH --output="/home/%u/logs/%A_pam_gpu.log"
#SBATCH --job-name="pam-gpu"
set -e
RUN=${RUN:-gs://foundation-models/perch2-recreation/multihead_recipe_xmae_src03/2026-11-29_06-54-05}
CK=${CK:-final_model.pt}
LOCAL=/scratch/$USER/pam_ckpt/$(basename "$(dirname "$RUN")")_$(basename "$RUN")
mkdir -p "$LOCAL"
for f in config.yml multihead_label_maps.json "$CK"; do
  if [ ! -s "$LOCAL/$f" ]; then
    gsutil -q cp "$RUN/$f" "$LOCAL/$f.part.$SLURM_JOB_ID" && mv "$LOCAL/$f.part.$SLURM_JOB_ID" "$LOCAL/$f"
  fi
done
export CKPT=$LOCAL/$CK
export PYTHONPYCACHEPREFIX=/scratch/$USER/pycache/$SLURM_JOB_ID
export HF_HOME=/scratch/$USER/hf
trap 'rm -rf /scratch/$USER/pycache/$SLURM_JOB_ID' EXIT
if [[ "$ARGS" == calib* ]]; then
  export BC_SCORES=/scratch/$USER/pam_bc_classes
  mkdir -p "$BC_SCORES"
  if [ ! -s "$BC_SCORES/classes.json" ]; then
    cd ~/sound-event-detection
    UV_PROJECT_ENVIRONMENT=/scratch/$USER/venvs/sed_$SLURM_JOB_ID uv sync --frozen --no-default-groups --python 3.12
    UV_PROJECT_ENVIRONMENT=/scratch/$USER/venvs/sed_$SLURM_JOB_ID uv run --frozen --no-sync python -c "
import json,sys; from sound_event_detection.models import FrameDetector
m=FrameDetector.from_hf_hub('EarthSpeciesProject/sed-birdcode'); json.dump([str(c) for c in m.labels], open(sys.argv[1],'w'))" "$BC_SCORES/classes.json"
    rm -rf /scratch/$USER/venvs/sed_$SLURM_JOB_ID
  fi
fi
cd ~/avex
export UV_PROJECT_ENVIRONMENT=/scratch/$USER/venvs/avex_pam_$SLURM_JOB_ID
trap 'rm -rf /scratch/$USER/pycache/$SLURM_JOB_ID $UV_PROJECT_ENVIRONMENT' EXIT
TOK=$(curl -s -H 'Metadata-Flavor: Google' \
  http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token \
  | sed -E 's/.*"access_token":"([^"]+)".*/\1/')
export UV_KEYRING_PROVIDER=disabled
export UV_INDEX_ESP_PYPI_USERNAME=oauth2accesstoken
export UV_INDEX_ESP_PYPI_PASSWORD="$TOK"
uv sync --group project-dev --group gpu
echo "PAM $ARGS start=$(date +%s) host=$(hostname) ckpt=$CKPT"
uv run --no-sync python scripts/perch2/pam_pipeline.py $ARGS
echo "PAM $ARGS done=$(date +%s)"
