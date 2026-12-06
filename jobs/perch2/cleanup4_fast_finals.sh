#!/usr/bin/env bash
# Fourth NFS clean-up (user request 2026-11-30):
#   - fast-run final models (runs/perch2/fast/*/*/final_model*.pt): each deleted only after a same-size copy exists at
#     gs://foundation-models/perch2-recreation/fast/<run>/<ts>/ (uploaded first if missing). Skips runs still in the
#     queue and the fast KD teacher X_U_bb1_lme_ld85_s1 (fast K_U_* configs read it locally).
#   - fast-tier soundscape stores audioset_ens8, strong3_b1536, xcstrong_b96: uploaded to
#     gs://foundation-models/perch2-recreation/soundscape_pseudo/<name>/, verified per file, then deleted.
# sbatch jobs/perch2/cleanup4_fast_finals.sh
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output="/home/%u/logs/%j_perch2_cleanup4.log"
#SBATCH --job-name="perch2-cleanup4"
#SBATCH --qos=normal
PREFIX=gs://foundation-models/perch2-recreation
freed=0
verify_rm() {  # $1 local file, $2 GCS object
  local f=$1 g=$2 ls gs
  ls=$(stat -c %s "$f" 2>/dev/null) || return
  gs=$(gsutil ls -l "$g" 2>/dev/null | awk 'NR==1{print $1}')
  if [ "$gs" != "$ls" ]; then gsutil -q cp "$f" "$g"; gs=$(gsutil ls -l "$g" 2>/dev/null | awk 'NR==1{print $1}'); fi
  if [ "$gs" = "$ls" ]; then rm -f "$f"; freed=$((freed + ls)); else echo "KEPT $f: GCS '$gs' vs local $ls"; fi
}
cd ~/avex/runs/perch2 || exit 1
running=$(squeue -h -u "$USER" -o %j 2>/dev/null | sed -nE 's/^h[ca]-//p' | tr '\n' ' ')
echo "skipping queued/running fast runs: $running"
n=0
for f in fast/*/*/final_model*.pt; do
  [ -f "$f" ] || continue
  run=$(echo "$f" | cut -d/ -f2)
  [ "$run" = "X_U_bb1_lme_ld85_s1" ] && continue
  case " $running " in *" $run "*) continue ;; esac
  verify_rm "$f" "$PREFIX/$f"
  n=$((n + 1)); [ $((n % 50)) = 0 ] && echo "$n final models processed, freed $((freed / 1000000000)) GB"
done
echo "fast finals done ($n files), freed $((freed / 1000000000)) GB"

cd ~/esp-data-dev/perch2/soundscape_pseudo || exit 1
for s in audioset_ens8 strong3_b1536 xcstrong_b96; do
  [ -d "$s" ] || continue
  gsutil -q -m cp -r "$s" "$PREFIX/soundscape_pseudo/" 2>&1 | tail -2
  ok=1
  for f in "$s"/*; do
    [ -L "$f" ] && continue
    ls=$(stat -c %s "$f"); gs=$(gsutil ls -l "$PREFIX/soundscape_pseudo/$f" 2>/dev/null | awk 'NR==1{print $1}')
    [ "$gs" = "$ls" ] || { echo "MISMATCH $f: GCS '$gs' vs local $ls"; ok=0; }
  done
  if [ "$ok" = 1 ]; then s_b=$(du -sb "$s" | cut -f1); rm -rf "$s"; freed=$((freed + s_b)); echo "deleted store $s ($s_b bytes, in GCS)"; else echo "KEPT store $s"; fi
done
echo "CLEANUP4 done: freed $((freed / 1000000000)) GB"; df -h ~ | tail -1
