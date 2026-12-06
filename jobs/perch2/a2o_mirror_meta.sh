#!/usr/bin/env bash
# Characterise the A2O mirror (FLAC headers from GCS + public A2O API metadata) -> ~/esp-data-dev/perch2/pam/a2o/.
#SBATCH --partition=cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=2:00:00
#SBATCH --job-name=a2o-meta
#SBATCH --output=/home/%u/logs/%j_a2o_meta.log
set -u
V=/scratch/$USER/a2o_meta_venv_$SLURM_JOB_ID
trap 'rm -rf "$V"' EXIT
export UV_KEYRING_PROVIDER=disabled
uv venv -q --python 3.12 "$V" && uv pip install -q --python "$V/bin/python" --default-index https://pypi.org/simple polars requests || exit 1
"$V/bin/python" -I ~/avex/scripts/perch2/a2o/a2o_mirror_meta.py ~/esp-data-dev/a2o_mirror/_mirror_list_157695.txt ~/esp-data-dev/perch2/pam/a2o
echo "A2O_META_END rc=$?"
