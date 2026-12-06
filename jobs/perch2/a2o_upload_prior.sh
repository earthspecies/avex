#!/usr/bin/env bash
# Copy ~/esp-data-dev/a2o_mirror/magpie_match_prior (32 kHz mono FLAC clips, as-is) to
# gs://esp-data-ingestion/a2o/magpie_match_prior/<recording_id>/<offset>.flac. Resumable (existing objects of the same
# size are skipped). The NFS copy is NOT deleted.
#   W=$(sbatch --parsable --array=0-3 jobs/perch2/a2o_upload_prior.sh)
#   sbatch --dependency=afterany:$W --export=ALL,STAGE=verify jobs/perch2/a2o_upload_prior.sh
#SBATCH --partition=cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=4G
#SBATCH --time=4:00:00
#SBATCH --job-name=a2o-upload
#SBATCH --output=/home/%u/logs/%A_%a_a2o_upload.log
set -u
SRC=$HOME/esp-data-dev/a2o_mirror/magpie_match_prior
GS=gs://esp-data-ingestion/a2o/magpie_match_prior
REC=$HOME/esp-data-dev/perch2/pam/a2o/upload_prior
export UV_CACHE_DIR=/scratch/$USER/uvcache
RUN="uv run -q --no-project --python 3.12 --with requests --with soundfile python -I $HOME/avex/scripts/perch2/a2o/upload_tree.py"
if [ "${STAGE:-upload}" = verify ]; then
  $RUN verify "$SRC" "$GS" "$REC" 24
else
  THREADS=${THREADS:-16} $RUN upload "$SRC" "$GS" "${SLURM_ARRAY_TASK_ID:-0}" "${WORKERS:-4}" "$REC"
fi
echo "A2O_UPLOAD_END stage=${STAGE:-upload} rc=$?"
