#!/usr/bin/env bash
# Probe the structure of the rana_sierrae and duponts_lark_calls source archives (no outputs kept
# except file listings). Submit:
#   sbatch --partition=cpu --qos=naturelm --mem=16G --cpus-per-task=4 --time=3:00:00 \
#     --job-name=perch2-rep-ingest2 --output=/home/%u/logs/%j_perch2_rep_ingest2.log \
#     jobs/perch2/rana_lark_repertoire_probe.sh
cd ~/avex
S=/scratch/$USER/rep_ingest2_$SLURM_JOB_ID
mkdir -p "$S/rana" "$S/lark"
trap 'rm -rf "$S"' EXIT
OUT=~/esp-data-dev/perch2/repertoire_val
mkdir -p "$OUT/rana_sierrae" "$OUT/duponts_lark_calls"
echo "== host $(hostname); ffmpeg: $(command -v ffmpeg || echo none); unzip: $(command -v unzip || echo none)"
df -h /scratch | tail -1
PY=~/avex/.venv/bin/python
"$PY" -I -c 'import soundfile as sf, numpy, scipy; print("soundfile", sf.__version__, sf.__libsndfile_version__, "numpy", numpy.__version__, "scipy", scipy.__version__); print("MP3" in sf.available_formats())'

echo "== RANA"
curl -sSL --fail -o "$S/rana/rana.zip" 'https://zenodo.org/records/10161619/files/rana_sierrae_2022.zip?download=1' || echo "RANA DOWNLOAD FAILED"
ls -l "$S/rana"
unzip -Z1 "$S/rana/rana.zip" > "$OUT/rana_sierrae/_source_listing.txt"
wc -l "$OUT/rana_sierrae/_source_listing.txt"
grep -v -E '\.mp3$|selections\.txt$' "$OUT/rana_sierrae/_source_listing.txt" | head -40
grep -c -E '\.mp3$' "$OUT/rana_sierrae/_source_listing.txt"; grep -c 'selections.txt$' "$OUT/rana_sierrae/_source_listing.txt"
grep -E '\.mp3$' "$OUT/rana_sierrae/_source_listing.txt" | head -3
( cd "$S/rana" && unzip -q rana.zip -d x )
for f in $(find "$S/rana/x" -name '*.csv' -o -name '*.md' -o -name '*.txt' -not -name '*selections.txt' | grep -v __MACOSX); do echo "--- $f"; head -c 1500 "$f"; echo; done
echo "--- selection tables: headers"
find "$S/rana/x" -name '*selections.txt' | grep -v __MACOSX | xargs -d '\n' head -q -n1 | sort | uniq -c
T=$(find "$S/rana/x" -name '*selections.txt' | grep -v __MACOSX | xargs -d '\n' wc -l | sort -n | tail -2 | head -1 | awk '{print $2}')
echo "--- example $T"; cat "$T" | head -30
"$PY" -I - "$S/rana/x" <<'PYEOF'
import sys, glob, os, collections, soundfile as sf
root = sys.argv[1]
mp3 = sorted(p for p in glob.glob(root + "/**/*.mp3", recursive=True) if "__MACOSX" not in p)
c = collections.Counter()
for p in mp3[:50]:
    i = sf.info(p); c[(i.samplerate, i.channels, round(i.duration, 2), i.subtype)] += 1
print("mp3 info (first 50):", c)
PYEOF

echo "== LARK"
for f in Metadata.csv Call_binary_matrix.csv Technical_validation.R; do
  curl -sSL --fail -o "$S/lark/$f" "https://zenodo.org/api/records/17264917/files/$f/content" || echo "LARK $f DOWNLOAD FAILED"
done
echo "--- Metadata.csv"; cat "$S/lark/Metadata.csv" | head -c 6000; echo
echo "--- Call_binary_matrix.csv"; head -c 1500 "$S/lark/Call_binary_matrix.csv"; echo; wc -l "$S/lark/"*.csv
echo "--- Technical_validation.R"; head -c 3000 "$S/lark/Technical_validation.R"; echo
curl -sSL --fail -o "$S/lark/Call.zip" 'https://zenodo.org/api/records/17264917/files/Call.zip/content' || echo "LARK Call.zip DOWNLOAD FAILED"
ls -l "$S/lark"; md5sum "$S/lark/Call.zip"
unzip -Z1 "$S/lark/Call.zip" > "$OUT/duponts_lark_calls/_source_listing.txt"
wc -l "$OUT/duponts_lark_calls/_source_listing.txt"
head -60 "$OUT/duponts_lark_calls/_source_listing.txt"
echo "--- extensions"; sed -E 's/.*\.([A-Za-z0-9]+)$/\1/; t; s/.*/(none)/' "$OUT/duponts_lark_calls/_source_listing.txt" | sort | uniq -c
echo "--- non-audio"; grep -v -i -E '\.(wav|mp3|flac)$|/$' "$OUT/duponts_lark_calls/_source_listing.txt" | head -40
( cd "$S/lark" && unzip -q Call.zip -d x )
for f in $(find "$S/lark/x" -type f -not -iname '*.wav' | grep -v __MACOSX | head -5); do echo "--- $f"; head -c 2000 "$f"; echo; done
"$PY" -I - "$S/lark/x" <<'PYEOF'
import sys, glob, collections, soundfile as sf, numpy as np
root = sys.argv[1]
w = sorted(p for p in glob.glob(root + "/**/*", recursive=True) if p.lower().endswith((".wav", ".mp3", ".flac")) and "__MACOSX" not in p)
c = collections.Counter(); d = []
for p in w:
    try:
        i = sf.info(p); c[(i.samplerate, i.channels, i.subtype)] += 1; d.append(i.duration)
    except Exception as e:
        c[("ERR", str(e)[:60])] += 1
print("n audio", len(w), c)
d = np.array(d); print("duration quantiles 0/5/25/50/75/95/100:", np.percentile(d, [0, 5, 25, 50, 75, 95, 100]).round(3), "total s", d.sum().round(1))
PYEOF
echo "PROBE DONE"
