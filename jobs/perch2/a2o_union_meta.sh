#!/usr/bin/env bash
# Union of the A2O clip prefixes (magpie_match_prior first, then magpie_v1) + per-clip metadata (FLAC headers, public
# A2O API) -> ~/esp-data-dev/perch2/pam/a2o/union_clips.parquet (+ union_summary.json). CPU only.
#SBATCH --partition=cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=4:00:00
#SBATCH --job-name=a2o-union-meta
#SBATCH --output=/home/%u/logs/%j_a2o_union_meta.log
set -u
OUT=$HOME/esp-data-dev/perch2/pam/a2o
W=/scratch/$USER/a2o_union_$SLURM_JOB_ID
mkdir -p "$W/meta"; trap 'rm -rf "$W"' EXIT
export UV_CACHE_DIR=/scratch/$USER/uvcache
PY="uv run -q --no-project --python 3.12 --with requests --with polars --with soundfile python -I"
$PY ~/avex/scripts/perch2/a2o/union_list.py "$OUT/union_list.txt" gs://esp-data-ingestion/a2o/magpie_match_prior gs://esp-data-ingestion/a2o/magpie_v1 || exit 1
$PY ~/avex/scripts/perch2/a2o/a2o_mirror_meta.py "$OUT/union_list.txt" "$W/meta" || exit 1
cp "$W/meta/mirror_clips.parquet" "$OUT/union_clips.parquet"; cp "$W/meta/mirror_summary.json" "$OUT/union_summary.json"
echo "A2O_UNION_META_END"
