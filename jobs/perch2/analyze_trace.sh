#!/usr/bin/env bash
# Summarise profiler traces on a CPU node: sbatch --export=ALL,TRACES="path1 path2" jobs/perch2/analyze_trace.sh
#SBATCH --partition=t4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --output="/home/%u/logs/%A_speed_trace.log"
#SBATCH --job-name="hc-speed-trace"
#SBATCH --qos=normal
#SBATCH --time=47:00:00
cd ~/avex
for t in $TRACES; do python3 scripts/perch2/analyze_trace.py "$t" ${NSTEPS:-10}; echo; done
