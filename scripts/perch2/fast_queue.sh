#!/usr/bin/env bash
# File-based queue for fast experiments: serves runs/perch2/fast/queue.txt.
#   H100: up to MAX_HC (default 5) jobs named hc-*.
#   A100: up to MAX_A100 (default 4) jobs named ha-*, ONLY while no OTHER USER has a job (running or
#         pending) on the a100-40 partition (the user's own other jobs do not count). As soon as another user does, every ha-* job is cancelled
#         and its experiment goes back to the front of the queue.
# Lines: an experiment name made by `fast_exp.py make`, or
#        `raw|<job name>|<sbatch --export string>|<job script>` (raw lines run on H100 only).
cd /mnt/home/avex
Q=runs/perch2/fast/queue.txt
MAX_HC=${MAX_HC:-5}
MAX_A100=${MAX_A100:-4}
SSH="timeout 40 ssh -o BatchMode=yes -o ConnectTimeout=15 -o IdentityAgent=none slurm-login"
idle=0
drop_line() { python3 - "$Q" "$1" <<'PY'
import sys
q, line = sys.argv[1], sys.argv[2]
rows = open(q).read().split("\n")
for i, r in enumerate(rows):
    if r.strip() == line.strip():
        del rows[i]
        break
open(q, "w").write("\n".join(rows))
PY
}
while true; do
  st=$($SSH 'echo "HC $(squeue -h -u $USER -o %j | grep -c "^hc-")"; echo "OTHERS $(squeue -h -p a100-40 -o "%u %j" | grep -vc "^$USER ")"; echo "MINE $(squeue -h -u $USER -p a100-40 -o %j | grep "^ha-" | tr "\n" " ")"' 2>/dev/null)
  hc=$(echo "$st" | awk '/^HC /{print $2}'); others=$(echo "$st" | awk '/^OTHERS /{print $2}')
  mine=$(echo "$st" | sed -n 's/^MINE //p')
  if [ -z "$hc" ] || [ -z "$others" ]; then sleep 20; continue; fi
  if [ "$others" -gt 0 ] && [ -n "${mine// /}" ]; then
    # someone else wants the A100s: pull our jobs and put the experiments back at the front
    $SSH 'squeue -h -u $USER -p a100-40 -o "%i %j" | awk "\$2 ~ /^ha-/ {print \$1}" | xargs -r scancel' 2>/dev/null
    for j in $mine; do printf '%s\n' "${j#ha-}"; done | cat - "$Q" > "$Q.tmp" && mv "$Q.tmp" "$Q"
    echo "$(date -u +%H:%M) A100 in use by others: cancelled and requeued: $mine"
    sleep 30; continue
  fi
  line=$(grep -v '^\s*$' "$Q" 2>/dev/null | grep -v '^#' | head -1)
  named=$(grep -v '^\s*$' "$Q" 2>/dev/null | grep -v '^#' | grep -v '^raw|' | head -1)
  if [ -z "$line" ]; then
    # keep running (to yield A100s to other users) while any ha-* job of ours is still on the A100s
    if [ -n "${mine// /}" ]; then idle=0; else idle=$((idle + 1)); fi
    [ "$idle" -gt 60 ] && { echo "QUEUE_EMPTY_20MIN"; exit 0; }
    sleep 20; continue
  fi
  idle=0
  did=0
  if [ "$hc" -lt "$MAX_HC" ]; then
    if [[ "$line" == raw\|* ]]; then
      IFS='|' read -r _ jn ex js <<< "$line"
      out=$($SSH "cd ~/avex && sbatch --parsable --job-name=hc-$jn --export=ALL,$ex $js" 2>/dev/null)
    else
      cfg=configs/run_configs/perch2/fast/$line.yml
      if [ ! -f "$cfg" ]; then echo "no config for $line; dropped"; out=0; else
        out=$($SSH "cd ~/avex && sbatch --parsable --job-name=hc-$line --export=ALL,CONFIG=$cfg jobs/perch2/fastmode_run.sh" 2>/dev/null)
        [[ "$out" =~ ^[0-9]+$ ]] && mkdir -p "runs/perch2/fast/$line" && echo "$out" > "runs/perch2/fast/$line/JOBID"
      fi
    fi
    if [[ "$out" =~ ^[0-9]+$ ]]; then echo "$(date -u +%H:%M) submitted $line job=$out"; drop_line "$line"; did=1; fi
  elif [ "$others" -eq 0 ] && [ -n "$named" ] && [ "$(echo $mine | wc -w)" -lt "$MAX_A100" ]; then
    cfg=configs/run_configs/perch2/fast/$named.yml
    if [ ! -f "$cfg" ]; then echo "no config for $named; dropped"; drop_line "$named"; did=1; else
      out=$($SSH "cd ~/avex && sbatch --parsable --partition=a100-40 --cpus-per-gpu=12 --mem=100G --job-name=ha-$named --export=ALL,CONFIG=$cfg jobs/perch2/fastmode_run.sh" 2>/dev/null)
      if [[ "$out" =~ ^[0-9]+$ ]]; then
        mkdir -p "runs/perch2/fast/$named"; echo "$out" > "runs/perch2/fast/$named/JOBID"; echo "$(date -u +%H:%M) submitted $named job=$out (A100)"; drop_line "$named"; did=1
      fi
    fi
  fi
  [ "$did" = 1 ] && sleep 5 || sleep 20
done
