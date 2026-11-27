#!/usr/bin/env bash
# Build the rana_sierrae and duponts_lark_calls call-type validation sets under
# ~/esp-data-dev/perch2/repertoire_val/. CPU only; downloads go to node-local scratch and are removed.
#   sbatch --partition=cpu --qos=naturelm --mem=16G --cpus-per-task=4 --time=3:00:00 \
#     --job-name=perch2-rep-ingest2 --output=/home/%u/logs/%j_perch2_rep_ingest2.log \
#     [--export=ALL,ONLY=rana|lark] jobs/perch2/rana_lark_repertoire_build.sh
cd ~/avex
S=/scratch/$USER/rep_ingest2_$SLURM_JOB_ID
export PYTHONPYCACHEPREFIX=/scratch/$USER/pycache/$SLURM_JOB_ID
# Archives extracted with unzip can contain read-only directories: chmod before removing. The glob also
# removes what an earlier probe job of this task left behind on this node.
trap 'chmod -R u+rwX /scratch/$USER/rep_ingest2_* 2>/dev/null; rm -rf /scratch/$USER/rep_ingest2_* /scratch/$USER/pycache/$SLURM_JOB_ID; echo "scratch left: $(ls -d /scratch/$USER/rep_ingest2_* 2>/dev/null | wc -l)"' EXIT
mkdir -p "$S/rana" "$S/lark" "$S/tmp"
OUT=~/esp-data-dev/perch2/repertoire_val
SCRIPTS=~/avex/scripts/perch2/repertoire
echo "== host $(hostname) $(date -Is); ffmpeg: $(command -v ffmpeg || echo none)"

TOK=$(curl -s -H 'Metadata-Flavor: Google' \
  http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token \
  | sed -E 's/.*"access_token":"([^"]+)".*/\1/')
export UV_KEYRING_PROVIDER=disabled
export UV_INDEX_ESP_PYPI_USERNAME=oauth2accesstoken
export UV_INDEX_ESP_PYPI_PASSWORD="$TOK"
uv sync --group project-dev --group gpu || { echo "UV SYNC FAILED"; exit 1; }
PY=$(uv run --no-sync python -c 'import sys; print(sys.executable)')
echo "python: $PY"
"$PY" -I -c 'import soundfile as sf, numpy, scipy; print("soundfile", sf.__version__, "libsndfile", sf.__libsndfile_version__, "numpy", numpy.__version__, "scipy", scipy.__version__, "MP3:", "MP3" in sf.available_formats())' \
  || { echo "PYTHON DEPS MISSING"; exit 1; }

if [ "${ONLY:-rana}" = rana ] || [ -z "${ONLY:-}" ]; then
  echo "== RANA"
  curl -sSL --fail -o "$S/rana/rana_sierrae_2022.zip" \
    'https://zenodo.org/records/10161619/files/rana_sierrae_2022.zip?download=1' || { echo "RANA DOWNLOAD FAILED"; exit 1; }
  md5sum "$S/rana/rana_sierrae_2022.zip"
  rm -rf "$OUT/rana_sierrae/audio"
  "$PY" -I "$SCRIPTS/rana_sierrae_build.py" "$S/rana/rana_sierrae_2022.zip" "$OUT/rana_sierrae" "$S/tmp" || { echo "RANA BUILD FAILED"; exit 1; }
  echo "rana wav files: $(ls "$OUT/rana_sierrae/audio" | wc -l)"
fi

if [ "${ONLY:-lark}" = lark ] || [ -z "${ONLY:-}" ]; then
  echo "== LARK"
  for f in Metadata.csv Call_binary_matrix.csv Call.zip; do
    curl -sSL --fail -o "$S/lark/$f" "https://zenodo.org/api/records/17264917/files/$f/content" || { echo "LARK $f DOWNLOAD FAILED"; exit 1; }
  done
  echo "2bd91ff9d5487f37569edcd58d81e743  $S/lark/Call.zip" | md5sum -c - || { echo "LARK MD5 MISMATCH"; exit 1; }
  rm -rf "$OUT/duponts_lark_calls/audio"
  mkdir -p "$OUT/duponts_lark_calls"
  cp "$S/lark/Metadata.csv" "$OUT/duponts_lark_calls/source_Metadata.csv"
  "$PY" -I "$SCRIPTS/duponts_lark_calls_build.py" "$S/lark/Call.zip" "$S/lark/Metadata.csv" \
    "$S/lark/Call_binary_matrix.csv" "$OUT/duponts_lark_calls" || { echo "LARK BUILD FAILED"; exit 1; }
  echo "lark wav files: $(ls "$OUT/duponts_lark_calls/audio" | wc -l)"
fi
echo "BUILD DONE $(date -Is)"
