#!/usr/bin/env bash
# Range-filter a soundscape pseudolabel store (CPU only; sound-event-detection environment).
# sbatch --export=ALL,SRC=dart_holdout_birdcode,OUT=dart_holdout_birdcode_geo jobs/perch2/range_mask_store.sh
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=2:00:00
#SBATCH --output="/home/%u/logs/%j_perch2_rangemask.log"
#SBATCH --job-name="perch2-rangemask"
#SBATCH --qos=naturelm

cd ~/sound-event-detection
export PYTHONPYCACHEPREFIX=/scratch/$USER/pycache/$SLURM_JOB_ID
set -e
uv sync --frozen
if [ -n "${CONTEXT_ARGS:-}" ]; then
  IFS=';' read -ra SETS <<< "$CONTEXT_ARGS"
  for a in "${SETS[@]}"; do srun uv run --frozen --no-sync python ~/avex/scripts/perch2/context_smooth_store.py $a; done
  echo "CONTEXT done=$(date +%s)"; exit 0
fi
for pair in ${PAIRS:-$SRC:$OUT}; do
  srun uv run --frozen --no-sync python ~/avex/scripts/perch2/range_mask_store.py "${pair%%:*}" "${pair##*:}"
done
echo "RANGEMASK done=$(date +%s)"
