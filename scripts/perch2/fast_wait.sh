#!/usr/bin/env bash
# Wait (up to WAIT_S seconds, default 540) for a fast-feedback experiment; prints its state.
#   DONE    -> evaluation finished; result line(s) follow
#   FAILED  -> the job errored; the last error lines follow (resubmit with fast_submit.sh)
#   RUNNING -> still going; call again
name=$1
job=$(cat "/mnt/home/avex/runs/perch2/fast/$name/JOBID" 2>/dev/null) || { echo "UNKNOWN $name (not submitted)"; exit 1; }
log=/mnt/home/logs/${job}_perch2_fastmode.log
end=$(( $(date +%s) + ${WAIT_S:-540} ))
while [ "$(date +%s)" -lt "$end" ]; do
  if [ -f "$log" ]; then
    if grep -q "^wrote .*fastmode_eval" "$log"; then
      echo "DONE $name job=$job"; grep -E "^  (val|pow|ho |ott |da ) |EVALUATION FAILED" "$log" | cut -c1-200; exit 0
    fi
    if grep -qE "srun: error|FASTMODE eval_done" "$log"; then
      echo "FAILED $name job=$job"; tr '\r' '\n' < "$log" | grep -E "Error|error:" | sort | uniq -c | sort -rn | head -5 | cut -c1-220; exit 3
    fi
  fi
  sleep 20
done
echo "RUNNING $name job=$job $(tr '\r' '\n' < "$log" 2>/dev/null | grep -oE '\[Epoch [0-9]+\][^|]*\|[^|]*' | tail -1 | cut -c1-120)"
