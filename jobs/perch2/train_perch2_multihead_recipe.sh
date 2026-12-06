#!/usr/bin/env bash
# Recipe v1, 2 GPUs (DDP: one task per GPU). Submit: sbatch jobs/perch2/train_perch2_multihead_recipe.sh
#SBATCH --partition=h100-80
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=2
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-gpu=24
#SBATCH --mem=380G
#SBATCH --output="/home/%u/logs/%A_perch2_recipe.log"
#SBATCH --job-name="perch2-recipe-v1"
#SBATCH --qos=normal
#SBATCH --time=47:00:00

cd ~/avex
# Per-job bytecode cache: right after an edit NFS can still report the old mtime, and Python
# then runs the stale .pyc from the shared __pycache__ (this mixed old and new code in one job).
export PYTHONPYCACHEPREFIX=/scratch/$USER/pycache/$SLURM_JOB_ID
# Batch files of the file transport (if enabled) and the bytecode cache are removed when the job ends.
# Local copies of cloud files (checkpoint uploads with a gs:// output_dir, resume downloads) go to /scratch.
source jobs/perch2/gcs_local_cache_env.sh
trap 'rm -rf /scratch/$USER/avex_batches/$SLURM_JOB_ID /scratch/$USER/pycache/$SLURM_JOB_ID "$CLOUDPATHLIB_LOCAL_CACHE_DIR" "$ESP_CACHE_HOME" "$WANDB_DIR"' EXIT
TOK=$(curl -s -H 'Metadata-Flavor: Google' \
  http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token \
  | sed -E 's/.*"access_token":"([^"]+)".*/\1/')
export UV_KEYRING_PROVIDER=disabled
export UV_INDEX_ESP_PYPI_USERNAME=oauth2accesstoken
export UV_INDEX_ESP_PYPI_PASSWORD="$TOK"
uv sync --group project-dev --group gpu

# The H100 nodes' NVIDIA driver only supports CUDA 12.x, but the locked torch 2.11 wheel is the
# CUDA 13 build ("The NVIDIA driver on your system is too old (found version 12040)"). Swap in
# the CUDA 12.6 builds of the SAME versions for this job's venv only, then run without re-sync.
PY=$(uv run --no-sync python -c 'import sys; print(sys.executable)')
uv pip install --python "$PY" --reinstall-package torch --reinstall-package torchvision --reinstall-package torchaudio \
    torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu126
# alp-data branch david-nlm-alp: larger xeno-canto (734,910) / iNaturalist (776,087) train sets.
source jobs/perch2/alp_data_branch_env.sh
uv run --no-sync python -c 'import torch; print("torch", torch.__version__, "cuda", torch.version.cuda, torch.cuda.get_device_name(0))' || exit 1

# Rank 0 writes ~11 GB checkpoints to NFS while the other ranks wait; 5 min was not enough on
# 2026-11-28 (three runs died in NCCL watchdog timeouts right after epoch end).
export AVEX_DDP_TIMEOUT_MIN=${AVEX_DDP_TIMEOUT_MIN:-60}
# AUTO_RESUME=1 (off by default): for runs split into time-limited pieces (h100-short, 4 h; or requeued h100-low).
# Resume from the highest checkpoint_epoch_NNN.pt under the config's gs:// output_dir (any timestamped subdir);
# exit at once when a final_model.pt already exists there.
PATCH=()
if [[ "${AUTO_RESUME:-0}" == 1 ]]; then
  AOUT=$(grep -E '^output_dir:' "${CONFIG}" | sed -E 's/output_dir: *"?([^" ]*)"?.*/\1/')
  if gsutil -q ls "${AOUT%/}/*/final_model.pt" >/dev/null 2>&1; then echo "AUTO_RESUME: final_model.pt exists under $AOUT, nothing to do"; exit 0; fi
  LAST=$(gsutil ls "${AOUT%/}/*/checkpoint_epoch_*.pt" 2>/dev/null | awk -F'checkpoint_epoch_' '{print $2" "$0}' | sort -n | tail -1 | cut -d' ' -f2)
  if [[ -n "$LAST" ]]; then PATCH=(--patch "resume_from_checkpoint=$LAST"); echo "AUTO_RESUME: resuming from $LAST"; else echo "AUTO_RESUME: no checkpoint yet, starting fresh"; fi
fi
srun uv run --no-sync avex train \
    --config ${CONFIG:-configs/run_configs/perch2/perch2_multihead_recipe_v1.yml} "${PATCH[@]}"
# A gs:// output_dir is already in the cloud. A local one is archived to GCS when the run ends.
OUT=$(grep -E '^output_dir:' "${CONFIG:-configs/run_configs/perch2/perch2_multihead_recipe_v1.yml}" | sed -E 's/output_dir: *"?([^" ]*)"?.*/\1/')
if [[ "$OUT" != gs://* ]]; then
  OUT=${OUT#./}
  gsutil -q -m rsync -r "$OUT" "gs://foundation-models/perch2-recreation/$(basename "$OUT")" && echo "RECIPE archived $OUT"
fi
