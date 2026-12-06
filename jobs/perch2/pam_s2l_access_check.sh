#!/usr/bin/env bash
# S2L access check on a compute node: earthaccess login (existing ~/.netrc; never read here), one granule, throughput
# at 1/4/16/32 concurrent downloads, collection licence/citation.   sbatch jobs/perch2/pam_s2l_access_check.sh
#SBATCH --partition=t4
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --output="/home/%u/logs/%A_pam_s2l_access.log"
#SBATCH --job-name="pam-s2l-access"
cd ~/avex
export UV_CACHE_DIR=/scratch/$USER/uvcache
uv run --no-project --with earthaccess --with polars python scripts/perch2/pam_s2l_access_check.py \
    ~/esp-data-dev/perch2/pam/s2l/nasa_s2l.parquet ${LEVELS:-1,4,16,32} ${PER:-48}
