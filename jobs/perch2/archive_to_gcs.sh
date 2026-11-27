#!/usr/bin/env bash
# Copy run outputs to GCS (CPU only). Fast runs: final weights (+EMA), config, label maps, result JSONs of
# the latest finished attempt. Full run(s): every checkpoint (rsync, so it can be re-run as training goes on).
# sbatch jobs/perch2/archive_to_gcs.sh
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output="/home/%u/logs/%j_perch2_archive.log"
#SBATCH --job-name="perch2-archive"
#SBATCH --qos=naturelm
PREFIX=${GCS_PREFIX:-gs://foundation-models/perch2-recreation}
cd ~/avex/runs/perch2
echo test > /tmp/perch2_write_test_$$ && gsutil -q cp /tmp/perch2_write_test_$$ "$PREFIX/_write_test" && gsutil -q rm "$PREFIX/_write_test" \
  || { echo "ARCHIVE no write access to $PREFIX"; exit 1; }
for FULL in ${FULL_RUNS:-multihead_phase1_pseudo_bce}; do
  [ -d "$FULL" ] && gsutil -q -m rsync -r -x '.*\.tmp$' "$FULL" "$PREFIX/$FULL" && echo "ARCHIVE synced $FULL"
done
n=0
for d in fast/*/; do
  name=$(basename "$d")
  last=$(ls -dt "$d"*/ 2>/dev/null | head -1)
  [ -n "$last" ] && [ -f "${last}final_model.pt" ] || continue
  dest="$PREFIX/fast/$name/$(basename "$last")"
  gsutil -q ls "$dest/final_model.pt" >/dev/null 2>&1 && continue
  gsutil -q -m cp "${last}final_model.pt" "${last}"final_model_ema.pt "${last}config.yml" "${last}"*.json "$dest/" 2>&1 | grep -v "No URLs matched" | tail -1
  n=$((n + 1)); [ $((n % 20)) = 0 ] && echo "ARCHIVE $n fast runs uploaded"
done
echo "ARCHIVE done: $n fast runs uploaded; $(gsutil ls "$PREFIX/fast/" | wc -l) fast runs in bucket"
