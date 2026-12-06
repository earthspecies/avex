#!/usr/bin/env bash
# Ingest the A2O annotated soundscapes (Doohan, Roe, Denton; Zenodo 23108062, CC-BY 4.0):
# originals -> gs://esp-data-ingestion/a2o_doohan/raw/, 32 kHz mono FLAC -> .../audio_32k/,
# metadata CSVs -> .../metadata/ and ~/esp-data-dev/perch2/eval_data/a2o_doohan/ (no audio on NFS).
#SBATCH --partition=cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=3:00:00
#SBATCH --job-name=a2o-ingest
#SBATCH --output=/home/%u/logs/%j_a2o_ingest.log

set -u
GS=gs://esp-data-ingestion/a2o_doohan
NFS=~/esp-data-dev/perch2/eval_data/a2o_doohan
W=/scratch/$USER/a2o_ingest_$SLURM_JOB_ID
VENV=$W/venv
export UV_KEYRING_PROVIDER=disabled
trap 'rm -rf "$W"' EXIT
mkdir -p "$W/dl" "$NFS"
cd "$W"
echo "A2O node=$(hostname) $(date -Is)"
curl -sSL --retry 5 --max-time 3600 -o dl/doohan_a2o.zip \
  https://zenodo.org/api/records/23108062/files/doohan_a2o.zip/content || { echo "A2O download FAILED"; exit 1; }
ls -l dl/doohan_a2o.zip
echo "md5 $(md5sum dl/doohan_a2o.zip)"
mkdir -p x && (cd x && unzip -q ../dl/doohan_a2o.zip) || { echo "A2O unzip FAILED"; exit 1; }
R=$W/x/doohan_a2o_zenodo
gsutil -q cp dl/doohan_a2o.zip "$GS/raw/doohan_a2o.zip" || { echo "A2O raw zip upload FAILED"; exit 1; }
gsutil -q -m cp -r "$R"/site_* "$GS/raw/" && echo "A2O raw audio uploaded"
gsutil -q cp "$R"/*.csv "$R"/*.txt "$GS/metadata/" && cp "$R"/*.csv "$R"/*.txt "$NFS/"
uv venv --python 3.12 "$VENV" -q && uv pip install -q --python "$VENV/bin/python" --default-index https://pypi.org/simple \
    numpy soundfile soxr || exit 1
"$VENV/bin/python" -I ~/avex/scripts/perch2/a2o/resample_a2o.py "$R" "$W/out/audio_32k" || { echo "A2O resample FAILED"; exit 1; }
gsutil -q -m cp -r "$W"/out/audio_32k/site_* "$GS/audio_32k/" && echo "A2O 32k audio uploaded"
cp "$W/out/audio_index.csv" "$NFS/" && gsutil -q cp "$W/out/audio_index.csv" "$GS/metadata/"
# verify: download 12 random uploaded files back and decode them
mkdir -p "$W/verify"
gsutil ls "$GS/audio_32k/**.flac" | shuf -n 12 --random-source=<(yes) | while read -r u; do
  rel=${u#"$GS/audio_32k/"}; mkdir -p "$W/verify/$(dirname "$rel")"; gsutil -q cp "$u" "$W/verify/$rel"; done
"$VENV/bin/python" -I ~/avex/scripts/perch2/a2o/verify_a2o.py "$W/out/audio_index.csv" "$W/verify"
echo "A2O counts raw=$(gsutil ls "$GS/raw/**.flac" | wc -l) 32k=$(gsutil ls "$GS/audio_32k/**.flac" | wc -l)"
echo "A2O_END $(date -Is)"
