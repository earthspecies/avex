#!/usr/bin/env bash
# Second NFS clean-up (approved by the user 2026-11-29). Deletes a checkpoint only after a same-size copy is in GCS
# (uploads it first if missing):
#   - fast runs: checkpoint_epoch_*.pt and best_model.pt (final_model.pt stays local for evaluations / KD teachers)
#   - multihead_recipe_v1b, multihead_phase1_pseudo_bce, multihead_recipe_v1: periodic checkpoints (final/best stay)
# and deletes evaluation embedding caches (evaluation_results/**/*.h5; regenerated on every evaluation run).
# sbatch jobs/perch2/cleanup2_after_gcs.sh
#SBATCH --partition=t4
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output="/home/%u/logs/%j_perch2_cleanup2.log"
#SBATCH --job-name="perch2-cleanup2"
#SBATCH --qos=normal
PREFIX=gs://foundation-models/perch2-recreation
cd ~/avex/runs/perch2 || exit 1
freed=0
clean_dir() {  # $1: local dir (relative to runs/perch2); $2..: file basenames to delete once in GCS
  local d=$1; shift
  local files=() f
  for f in "$@"; do [ -f "$d/$f" ] && files+=("$d/$f"); done
  [ ${#files[@]} -eq 0 ] && return
  gsutil -q -m cp -n "${files[@]}" "$PREFIX/$d/" 2>&1 | grep -v "Skipping existing" | tail -2
  local listing; listing=$(gsutil ls -l "$PREFIX/$d/" 2>/dev/null)
  for f in "${files[@]}"; do
    local ls gs; ls=$(stat -c %s "$f")
    gs=$(echo "$listing" | awk -v n="$PREFIX/$f" '$3 == n {print $1}')
    if [ "$gs" = "$ls" ]; then rm -f "$f"; freed=$((freed + ls)); else echo "KEPT $f (GCS '$gs' vs local $ls)"; fi
  done
}
# Do not touch fast runs that are still running (their epoch checkpoints are the resume points).
running=$(squeue -h -u "$USER" -o %j 2>/dev/null | sed -nE 's/^h[ca]-//p' | tr '\n' ' ')
echo "running fast runs (skipped): $running"
n=0
for d in fast/*/*/; do
  d=${d%/}; run=$(echo "$d" | cut -d/ -f2)
  case " $running " in *" $run "*) continue ;; esac
  # shellcheck disable=SC2046
  clean_dir "$d" $(cd "$d" && ls checkpoint_epoch_*.pt best_model.pt 2>/dev/null)
  n=$((n + 1)); [ $((n % 50)) = 0 ] && echo "$n fast run dirs done, freed $((freed / 1000000000)) GB"
done
for run in multihead_recipe_v1b multihead_phase1_pseudo_bce multihead_recipe_v1; do
  for d in "$run"/*/; do
    d=${d%/}
    # shellcheck disable=SC2046
    clean_dir "$d" $(cd "$d" && ls checkpoint_epoch_*.pt 2>/dev/null)
  done
done
echo "checkpoints done, freed $((freed / 1000000000)) GB"
cd ~/avex/evaluation_results || exit 1
h5=$(find . -name '*.h5' -printf '%s\n' | awk '{s+=$1} END{print s+0}')
find . -name '*.h5' -delete
freed=$((freed + h5)); echo "deleted evaluation embedding caches: $((h5 / 1000000000)) GB"
echo "CLEANUP2 done: freed $((freed / 1000000000)) GB"; df -h ~ | tail -1
