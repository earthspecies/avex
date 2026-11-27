#!/usr/bin/env bash
# Submit a fast-feedback experiment made by `fast_exp.py make <name>`; prints the Slurm job id.
# Waits while MAX_HC (default 5) hill-climb jobs (names hc-*) are already queued or running.
name=$1
MAX_HC=${MAX_HC:-5}
cfg=configs/run_configs/perch2/fast/$name.yml
[ -f "/mnt/home/avex/$cfg" ] || { echo "no config $cfg"; exit 1; }
SSH="timeout 40 ssh -o BatchMode=yes -o ConnectTimeout=15 -o IdentityAgent=none slurm-login"
for attempt in $(seq 1 60); do
  n=$($SSH 'squeue -h -u $USER -o %j | grep -c "^hc-"' 2>/dev/null)
  if [ -n "$n" ] && [ "$n" -lt "$MAX_HC" ]; then
    out=$($SSH "cd ~/avex && sbatch --parsable --job-name=hc-$name --export=ALL,CONFIG=$cfg jobs/perch2/fastmode_run.sh" 2>/dev/null)
    if [[ "$out" =~ ^[0-9]+$ ]]; then
      echo "$out" > "/mnt/home/avex/runs/perch2/fast/$name/JOBID"
      echo "submitted $name job=$out log=/mnt/home/logs/${out}_perch2_fastmode.log"
      exit 0
    fi
  fi
  sleep 20
done
echo "could not submit $name (queue full or ssh failing)"; exit 2
