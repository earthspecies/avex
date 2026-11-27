#!/usr/bin/env bash
# Stage 1 (zebra): find the labelled plains-zebra call clips in GCS; fall back to one Dryad try.
RAW=$1
B=gs://esp-data-ingestion/beans-pro/v0.1.0/raw
echo "ZPROBE top-level matches:"
gsutil ls gs://esp-data-ingestion/ 2>&1 | grep -i -E "zebra|quagga|xie|equus"
gsutil ls gs://esp-ml-datasets/ 2>&1 | grep -i -E "zebra|quagga|xie|equus"
gsutil ls $B/ 2>&1 | grep -i -E "zebra|quagga"
echo "ZPROBE listing $B/zebra_descriptions/"
gsutil ls -r "$B/zebra_descriptions/**" > "$RAW/gcs_listing_zebra_descriptions.txt" 2>&1
wc -l "$RAW/gcs_listing_zebra_descriptions.txt"
sed 's#/[^/]*$##' "$RAW/gcs_listing_zebra_descriptions.txt" | sort | uniq -c | head -40
head -5 "$RAW/gcs_listing_zebra_descriptions.txt"
awk -F. '{print tolower($NF)}' "$RAW/gcs_listing_zebra_descriptions.txt" | sort | uniq -c
for d in zebra_4way zebra_4way_audio_desc; do
  echo "ZPROBE listing $B/$d/"; gsutil ls -r "$B/$d/**" 2>&1 | head -20
done
gsutil cp "$B/zebra_descriptions/test.jsonl" "$RAW/zebra_descriptions_test.jsonl"
wc -l "$RAW/zebra_descriptions_test.jsonl"
head -c 2500 "$RAW/zebra_descriptions_test.jsonl"; echo
NAUDIO=$(grep -c -i -E "\.(wav|flac|mp3|ogg)$" "$RAW/gcs_listing_zebra_descriptions.txt")
echo "ZPROBE audio files in bucket dir: $NAUDIO"
if [ "$NAUDIO" -lt 600 ]; then
  echo "ZPROBE fewer than 600 clips in GCS -> one unauthenticated Dryad attempt"
  for u in "https://datadryad.org/api/v2/files/3252931/download" \
           "https://datadryad.org/api/v2/versions/300706/download" \
           "https://datadryad.org/api/v2/datasets/doi%3A10.5061%2Fdryad.v9s4mw73w/download"; do
    f="$RAW/dryad_try_$(echo "$u" | md5sum | cut -c1-8).bin"
    code=$(curl -s -L --max-time 900 -A "python-requests (dataset ingest)" -o "$f" -w '%{http_code} %{size_download} %{content_type}' "$u")
    echo "ZPROBE dryad $u -> $code ; $(file -b "$f" | cut -c1-80)"
    if file -b "$f" | grep -qi "zip archive"; then mv "$f" "$RAW/dryad_$(echo "$u" | md5sum | cut -c1-8).zip"; echo "ZPROBE dryad download OK"; break; fi
    head -c 300 "$f"; echo; rm -f "$f"
  done
fi
echo "ZPROBE_DONE"
