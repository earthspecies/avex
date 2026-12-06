#!/usr/bin/env bash
# PAM pipeline CPU steps (scripts/perch2/pam_pipeline.py) in a small ephemeral uv env (no avex sync, nothing on NFS
# except metadata). Examples:
#   sbatch --export=ALL,ARGS="manifest upper_waiakea" jobs/perch2/pam_cpu.sh
#   sbatch --export=ALL,ARGS="download s2l 0 1",THREADS=16,LIMIT_HOURS=50 jobs/perch2/pam_cpu.sh   # staged ingest
#   sbatch --export=ALL,ARGS="ingest_manifest s2l" jobs/perch2/pam_cpu.sh
# S2L downloads: keep THREADS x workers <= 16 (no throttling seen up to 32 on 2026-11-30; 16 leaves a margin).
#SBATCH --partition=t4
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=40G
#SBATCH --output="/home/%u/logs/%A_pam_cpu.log"
#SBATCH --job-name="pam-cpu"
cd ~/avex
export UV_CACHE_DIR=/scratch/$USER/uvcache
export PYTHONPYCACHEPREFIX=/scratch/$USER/pycache/$SLURM_JOB_ID
trap 'rm -rf /scratch/$USER/pycache/$SLURM_JOB_ID' EXIT
echo "PAM $ARGS start=$(date +%s) host=$(hostname)"
uv run --no-project --python 3.12 --with polars --with soundfile --with scipy --with requests --with earthaccess \
    python scripts/perch2/pam_pipeline.py $ARGS
echo "PAM $ARGS done=$(date +%s) rc=$?"
