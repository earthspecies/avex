#!/usr/bin/env bash
# Fast-feedback run on the POW species: train, then evaluate on the held-out val set and on
# BirdSet POW. Usage:
#   sbatch --job-name=fast-<name> --export=ALL,CONFIG=configs/run_configs/perch2/fastmode_pow_baseline.yml \
#          jobs/perch2/fastmode_run.sh
#SBATCH --partition=h100-80
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-gpu=24
#SBATCH --mem=120G
#SBATCH --output="/home/%u/logs/%A_perch2_fastmode.log"
#SBATCH --job-name="perch2-fast"
#SBATCH --qos=normal
#SBATCH --time=47:00:00

cd ~/avex
# Per-job bytecode cache: right after an edit NFS can still report the old mtime, and Python
# then runs the stale .pyc from the shared __pycache__ (this mixed old and new code in one job).
export PYTHONPYCACHEPREFIX=/scratch/$USER/pycache/$SLURM_JOB_ID
# Batch files of the file transport (if enabled) and the bytecode cache are removed when the job ends.
trap 'rm -rf /scratch/$USER/avex_batches/$SLURM_JOB_ID /scratch/$USER/pycache/$SLURM_JOB_ID' EXIT
CONFIG=${CONFIG:-configs/run_configs/perch2/fastmode_pow_baseline.yml}
# NFS mirror of the fast-mode audio (scripts/perch2/stage_audio_mirror.py): files found there are
# read locally (~4x less CPU per window than GCS range requests), anything else still comes from GCS.
export AVEX_AUDIO_MIRROR=${AVEX_AUDIO_MIRROR-$HOME/esp-data-dev/perch2/audio_mirror}
TOK=$(curl -s -H 'Metadata-Flavor: Google' \
  http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token \
  | sed -E 's/.*"access_token":"([^"]+)".*/\1/')
export UV_KEYRING_PROVIDER=disabled
export UV_INDEX_ESP_PYPI_USERNAME=oauth2accesstoken
export UV_INDEX_ESP_PYPI_PASSWORD="$TOK"
uv sync --group project-dev --group gpu
PY=$(uv run --no-sync python -c 'import sys; print(sys.executable)')
if [[ "$(hostname)" == *h100* ]]; then
  # H100 driver supports CUDA 12.x only; the locked torch wheel is the CUDA 13 build.
  uv pip install --python "$PY" --reinstall-package torch --reinstall-package torchvision --reinstall-package torchaudio \
      torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu126
fi
# Opt-in extra packages for this job's venv only (pyproject/uv.lock untouched): EXTRA_PIP='pkg>=x ...'.
# A CLAP2-backbone config (multihead.backbone: clap2) needs open_clip_torch (and the timm>=1.0.30 it pulls in).
if [ -z "${EXTRA_PIP:-}" ] && grep -qE '^\s*backbone:\s*clap2\s*$' "$CONFIG"; then EXTRA_PIP='open_clip_torch>=4.2.1'; fi
if [ -n "${EXTRA_PIP:-}" ]; then
  TORCH_NOW=$("$PY" -c 'import torch; print(torch.__version__.split("+")[0])')
  # shellcheck disable=SC2086
  uv pip install --python "$PY" $EXTRA_PIP "torch==$TORCH_NOW"
  "$PY" -c 'import torch, timm; print("EXTRA_PIP done: torch", torch.__version__, "timm", timm.__version__)'
fi
source jobs/perch2/alp_data_branch_env.sh

OUT=$(grep -E '^output_dir:' "$CONFIG" | sed -E 's/output_dir: *"?([^"]*)"?/\1/')
echo "FASTMODE config=$CONFIG output_dir=$OUT start=$(date +%s)"
# Worker start-up can fail when another job of the same user ends on the node at that moment
# (its clean-up removes the new workers' semaphores: "SemLock._rebuild ... FileNotFoundError").
# That only happens in the first minutes, so retry a run that dies early.
ok=0
for attempt in 1 2 3; do
  t_try=$(date +%s)
  # Resume: a cancelled / requeued / crashed run continues from its last epoch checkpoint (NFS run dir).
  # Not restored: the mean-teacher EMA weights and the strategy step counter (ramp, mixup-off schedules restart).
  RESUME=""
  if [ "${NO_RESUME:-0}" != 1 ] && ! ls "$OUT"/*/final_model.pt >/dev/null 2>&1; then
    RESUME=$(ls -t "$OUT"/*/checkpoint_epoch_*.pt 2>/dev/null | head -1)
  fi
  if [ -n "$RESUME" ]; then
    echo "FASTMODE resuming from $RESUME"
    if srun uv run --no-sync avex train --config "$CONFIG" --patch "resume_from_checkpoint=$RESUME"; then ok=1; break; fi
  elif srun uv run --no-sync avex train --config "$CONFIG"; then ok=1; break; fi
  if [ $(( $(date +%s) - t_try )) -gt 240 ]; then break; fi
  echo "FASTMODE early failure (attempt $attempt); retrying"
  sleep 15
done
[ "$ok" = 1 ] || exit 1
echo "FASTMODE train_done=$(date +%s)"
srun uv run --no-sync python scripts/perch2/eval_fastmode.py "$OUT" final_model.pt
echo "FASTMODE eval_done=$(date +%s)"
# EMA-weights evaluation only on request (EVAL_EMA=1) or for runs that track an EMA without a mean-teacher loss:
# with EMA 0.99 it matches the student and cost ~3 min per mean-teacher run.
if { [ "${EVAL_EMA:-0}" = 1 ] || grep -q "track: true" "$CONFIG"; } && ls "$OUT"/*/final_model_ema.pt >/dev/null 2>&1; then
  srun uv run --no-sync python scripts/perch2/eval_fastmode.py "$OUT" final_model_ema.pt || echo "FASTMODE ema eval failed"
fi
# Archive to GCS (final weights, EMA weights, config, label maps, results). Intermediate checkpoints stay
# on NFS only until the run has finished; they are what a resume reads.
GCS=${GCS_PREFIX:-gs://foundation-models/perch2-recreation/fast}/$(basename "$OUT")
LAST=$(ls -dt "$OUT"/*/ | head -1)
if [ "${NO_UPLOAD:-0}" != 1 ] && [ -f "${LAST}final_model.pt" ]; then
  gsutil -q -m cp "${LAST}final_model.pt" "${LAST}"final_model_ema.pt "${LAST}config.yml" "${LAST}"*.json \
      "$GCS/$(basename "$LAST")/" 2>&1 | grep -v "No URLs matched" | tail -3
  gsutil ls "$GCS/$(basename "$LAST")/final_model.pt" >/dev/null 2>&1 && echo "FASTMODE uploaded $GCS/$(basename "$LAST")/" || echo "FASTMODE upload FAILED"
fi
