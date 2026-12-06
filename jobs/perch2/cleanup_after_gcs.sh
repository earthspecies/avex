#!/usr/bin/env bash
# Free NFS space: delete local checkpoints only after confirming a same-size copy in GCS (uploading first if
# missing). Also removes the speed-benchmark run folders and profiles (approved by the user 2026-11-29).
# sbatch jobs/perch2/cleanup_after_gcs.sh
#SBATCH --partition=t4
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=6:00:00
#SBATCH --output="/home/%u/logs/%j_perch2_cleanup.log"
#SBATCH --job-name="perch2-cleanup"
#SBATCH --qos=normal
PREFIX=gs://foundation-models/perch2-recreation
cd ~/avex/runs/perch2 || exit 1
freed=0
verify_rm() {  # $1 local path relative to runs/perch2, $2 GCS dest
  local f=$1 g=$2 ls gs
  ls=$(stat -c %s "$f" 2>/dev/null) || return
  gs=$(gsutil ls -l "$g" 2>/dev/null | awk 'NR==1{print $1}')
  if [ "$gs" != "$ls" ]; then gsutil -q cp "$f" "$g"; gs=$(gsutil ls -l "$g" 2>/dev/null | awk 'NR==1{print $1}'); fi
  if [ "$gs" = "$ls" ]; then rm -f "$f"; freed=$((freed + ls)); echo "deleted $f ($ls bytes, in GCS)"; else echo "KEPT $f: GCS size '$gs' != local $ls"; fi
}
X=multihead_recipe_xmae; M=multihead_recipe_xmae_mae; S=multihead_recipe_xmae_src03
FULL="$X/2026-11-27_21-59-38/best_model.pt"
# keep main-run epochs 20 and 28 for matched comparisons with src03 (epoch 20) and mae (epoch 28)
for e in 004 008 012 016; do FULL+=" $X/2026-11-27_21-59-38/checkpoint_epoch_$e.pt"; done
for e in 024 032 036 040 044; do FULL+=" $X/2026-11-28_04-26-57/checkpoint_epoch_$e.pt"; done
FULL+=" $M/2026-11-28_00-55-45/best_model.pt $M/2026-11-28_00-55-45/checkpoint_epoch_004.pt"
for e in 008 012 016 020 024; do FULL+=" $M/2026-11-28_04-26-56/checkpoint_epoch_$e.pt"; done
FULL+=" $S/2026-11-28_03-39-16/best_model.pt"
for e in 004 008 012 016; do FULL+=" $S/2026-11-28_04-26-50/checkpoint_epoch_$e.pt"; done
for f in $FULL; do verify_rm "$f" "$PREFIX/$f"; done
# Fast distillation runs: final_model.pt is in GCS; drop the epoch checkpoints and best_model.
for r in B_U_lme_s2 B_U_lme_ss_s1 K_U_kd K_U_kd09_rel K_U_kd_cos K_U_kd_cos_lme K_U_kd_lme K_U_kd_lme_s2 K_U_kd_lme_ss \
         K_U_kd_rel K_U_kd_rel_lme K_U_kd_rel_lme_s2 K_U_kd_rel_lme_ss K_U_kd_rel_lme_ss_s2 K_U_kd_rel_ss K_U_kdf_lme K_U_kdf_rel_lme; do
  for d in fast/$r/*/; do
    [ -f "${d}final_model.pt" ] || continue
    for f in "${d}checkpoint_epoch_001.pt" "${d}checkpoint_epoch_002.pt" "${d}best_model.pt"; do
      [ -f "$f" ] && verify_rm "$f" "$PREFIX/$f"
    done
    gsutil -q ls "$PREFIX/${d}final_model.pt" >/dev/null 2>&1 || verify_rm_final=1
    [ -n "$verify_rm_final" ] && { gsutil -q cp "${d}final_model.pt" "$PREFIX/${d}final_model.pt"; echo "uploaded ${d}final_model.pt (kept locally)"; unset verify_rm_final; }
  done
done
for d in speed/e2e_U_base_s1_repeat speed/e2e_U_base_s1_speed speed/prof; do
  [ -d "$d" ] && { s=$(du -sb "$d" | cut -f1); rm -rf "$d"; freed=$((freed + s)); echo "deleted $d ($s bytes)"; }
done
echo "CLEANUP done: freed $((freed / 1000000000)) GB"; df -h ~ | tail -1
