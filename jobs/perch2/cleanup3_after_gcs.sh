#!/usr/bin/env bash
# Third NFS clean-up (user request 2026-11-30). Deletes local copies that are verified in GCS:
#   - the A2O magpie clips (~/esp-data-dev/a2o_mirror/magpie_match_prior, 72,364 files, copied to
#     gs://esp-data-ingestion/a2o/magpie_match_prior/ and size-verified by jobs/perch2/a2o_upload_prior.sh);
#     re-checked here: object count and total bytes must match before anything is removed
#   - checkpoints of superseded / finished full-scale runs (each .pt only after a same-size GCS copy exists,
#     uploading first if missing): recipe_v1 (diverged), recipe_v1b, recipe_xmae_mae (dropped), the local
#     xmae_src03 folder (run finished; final is in GCS), and the smoke runs.
# Kept: multihead_recipe_xmae (epoch 20/28/final used by evaluations and as KD teacher), multihead_phase1_pseudo_bce
# (B3 baseline), fast-run final models, soundscape stores.
# sbatch jobs/perch2/cleanup3_after_gcs.sh
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=8:00:00
#SBATCH --output="/home/%u/logs/%j_perch2_cleanup3.log"
#SBATCH --job-name="perch2-cleanup3"
#SBATCH --qos=normal
PREFIX=gs://foundation-models/perch2-recreation
freed=0
verify_rm() {  # $1 local file, $2 GCS object
  local f=$1 g=$2 ls gs
  ls=$(stat -c %s "$f" 2>/dev/null) || return
  gs=$(gsutil ls -l "$g" 2>/dev/null | awk 'NR==1{print $1}')
  if [ "$gs" != "$ls" ]; then gsutil -q cp "$f" "$g"; gs=$(gsutil ls -l "$g" 2>/dev/null | awk 'NR==1{print $1}'); fi
  if [ "$gs" = "$ls" ]; then rm -f "$f"; freed=$((freed + ls)); echo "deleted $f ($ls bytes, in GCS)"; else echo "KEPT $f: GCS '$gs' vs local $ls"; fi
}
cd ~/avex/runs/perch2 || exit 1
for d in multihead_recipe_v1 multihead_recipe_v1b multihead_recipe_xmae_mae multihead_recipe_xmae_src03 multihead_smoke multihead_smoke_pseudo; do
  for f in "$d"/*/*.pt; do [ -f "$f" ] && verify_rm "$f" "$PREFIX/$f"; done
done
echo "checkpoints done, freed $((freed / 1000000000)) GB"

# A2O magpie clips: compare object count and total bytes with the local tree, then remove the local tree.
A=~/esp-data-dev/a2o_mirror/magpie_match_prior
if [ -d "$A" ]; then
  read -r ln lb < <(find "$A" -type f -name '*.flac' -printf '%s\n' | awk '{n++; s+=$1} END{print n+0, s+0}')
  read -r gn gb < <(gsutil ls -l -r "gs://esp-data-ingestion/a2o/magpie_match_prior/**" | awk '$1 ~ /^[0-9]+$/ && $3 ~ /\.flac$/ {n++; s+=$1} END{print n+0, s+0}')
  echo "A2O magpie: local $ln files / $lb bytes, GCS $gn files / $gb bytes"
  if [ "$ln" -gt 0 ] && [ "$ln" = "$gn" ] && [ "$lb" = "$gb" ]; then
    rm -rf "$A"; freed=$((freed + lb)); echo "deleted $A ($lb bytes, verified in GCS)"
  else
    echo "KEPT $A: counts or bytes differ"
  fi
fi
echo "CLEANUP3 done: freed $((freed / 1000000000)) GB"; df -h ~ | tail -1
