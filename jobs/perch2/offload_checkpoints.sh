#!/usr/bin/env bash
# Move intermediate / best-epoch checkpoints of FINISHED fast runs from NFS to GCS (upload, verify size, delete).
# A run counts as finished when its latest attempt has final_model.pt; runs in progress are not touched.
# final_model*.pt, configs and results stay on NFS.
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --output="/home/%u/logs/%j_perch2_offload.log"
#SBATCH --job-name="perch2-offload"
#SBATCH --qos=naturelm
PREFIX=${GCS_PREFIX:-gs://foundation-models/perch2-recreation}
cd ~/avex/runs/perch2
moved=0; bytes=0; failed=0
for d in fast/*/; do
  name=$(basename "$d")
  last=$(ls -dt "$d"*/ 2>/dev/null | head -1)
  [ -n "$last" ] && [ -f "${last}final_model.pt" ] || continue
  for f in "$d"*/checkpoint_epoch_*.pt "$d"*/best_model.pt; do
    [ -f "$f" ] || continue
    dest="$PREFIX/$f"
    size=$(stat -c %s "$f")
    gsutil -q cp "$f" "$dest" 2>/dev/null
    remote=$(gsutil ls -l "$dest" 2>/dev/null | awk 'NR==1{print $1}')
    if [ "$remote" = "$size" ]; then
      rm -f "$f"; moved=$((moved + 1)); bytes=$((bytes + size))
    else
      failed=$((failed + 1)); echo "OFFLOAD verify failed (kept local): $f local=$size remote=$remote"
    fi
  done
  [ $((moved % 50)) -lt 3 ] && echo "OFFLOAD progress: $moved files, $((bytes / 1073741824)) GiB (at $name)"
done
echo "OFFLOAD done: moved $moved files, $((bytes / 1073741824)) GiB; failures $failed"
df -h ~ | tail -1
