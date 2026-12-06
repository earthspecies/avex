"""Build the A2O (Doohan et al., Zenodo 23108062) annotation tables from the small metadata files.

Inputs (in <dir>): hoplite_annotations.csv, species.csv, hoplite_recordings_metadata.csv,
hoplite_deployments_metadata.csv, audio_index.csv (from resample_a2o.py).
Outputs (in <dir>):
  test.csv        one row per 5-min recording: audio_fp (original 22.05 kHz FLAC) and
                  32khz_path, duration, site metadata, selection_table (Raven-style TSV of the
                  positive boxes: Begin/End Time (s), Species (IOC scientific name), eBird Code, Common Name)
  test_5s.csv     one row per 5 s window (BirdSet "test_5s" style): window_start_sec/window_end_sec,
                  ebird_code_multilabel / species_multilabel (JSON lists; empty = no bird)
  species_labels.csv  eBird code, IOC scientific name, common name, n positive boxes
  a2o_eval_manifest.json  windows + labels for scripts/perch2/eval_fastmode.py (part ``a2o``)
A box counts for a window when it overlaps it by >= MIN_OVERLAP s (or lies wholly inside it).
The "negative" rows of hoplite_annotations.csv are whole-file absences, exactly the complement of
the positives, so they carry no extra information and are not used.

Usage: python build_a2o_manifest.py <dir>
"""

import csv
import io
import json
import sys
from collections import defaultdict
from pathlib import Path

WIN, MIN_OVERLAP = 5.0, 0.1
GS = "gs://esp-data-ingestion/a2o_doohan"
d = Path(sys.argv[1])


def rows(name: str) -> list[dict]:
    with open(d / name, newline="", encoding="utf-8-sig") as fh:
        return [{k.strip(): (v or "").strip() for k, v in r.items()} for r in csv.DictReader(fh)]


sp = {r["ScientificName"]: r for r in rows("species.csv")}
dur = {r["file"]: float(r["dur_in"]) for r in rows("audio_index.csv")}
rec_meta = {r["recording"]: r for r in rows("hoplite_recordings_metadata.csv")}
dep_meta = {r["deployment"]: r for r in rows("hoplite_deployments_metadata.csv")}
boxes = defaultdict(list)
missing_sp = set()
for r in rows("hoplite_annotations.csv"):
    if r["label_type"] != "positive":
        continue
    s = r["label"]
    if s not in sp:
        missing_sp.add(s)
    boxes[r["recording"]].append((float(r["start_offset_s"]), float(r["end_offset_s"]), s))
print("recordings with audio:", len(dur), "| with boxes:", len(boxes), "| labels not in species.csv:", sorted(missing_sp))
assert set(boxes) <= set(dur), set(boxes) - set(dur)

code_of = {s: sp[s]["code"] if s in sp else s for s in {b[2] for v in boxes.values() for b in v}}
n_box = defaultdict(int)
test, test5, wins = [], [], []
for rec in sorted(dur):
    T = dur[rec]
    dep = dep_meta.get(rec.split("/")[0], {})
    meta = rec_meta.get(rec, {})
    bx = sorted(boxes.get(rec, []))
    buf = io.StringIO()
    w = csv.writer(buf, delimiter="\t", lineterminator="\n")
    w.writerow(["Selection", "Begin Time (s)", "End Time (s)", "Species", "eBird Code", "Common Name"])
    for i, (a, b, s) in enumerate(bx, 1):
        w.writerow([i, f"{a:.4f}", f"{b:.4f}", s, code_of[s], sp.get(s, {}).get("CommonName", "")])
        n_box[s] += 1
    common = {
        "audio_fp": f"raw/{rec}",
        "32khz_path": f"audio_32k/{rec}",
        "duration": round(T, 4),
        "site": dep.get("site_name", ""),
        "deployment": rec.split("/")[0],
        "latitude": dep.get("latitude", ""),
        "longitude": dep.get("longitude", ""),
        "condition": dep.get("condition", ""),
        "date": meta.get("date", ""),
        "time": meta.get("time", ""),
    }
    test.append({**common, "n_boxes": len(bx), "selection_table": buf.getvalue()})
    k = 0
    while (k + 1) * WIN <= T + 1e-6:
        lo, hi = k * WIN, (k + 1) * WIN
        hit = sorted({s for a, b, s in bx if min(b, hi) - max(a, lo) >= min(MIN_OVERLAP, b - a) and b > lo and a < hi})
        codes = [code_of[s] for s in hit]
        test5.append({**common, "window_start_sec": lo, "window_end_sec": hi,
                      "ebird_code_multilabel": json.dumps(codes), "species_multilabel": json.dumps(hit)})
        wins.append({"file": rec, "start": lo, "labels": {"expert": codes}})
        k += 1

for name, data in (("test.csv", test), ("test_5s.csv", test5)):
    with open(d / name, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(data[0]))
        wr.writeheader()
        wr.writerows(data)
with open(d / "species_labels.csv", "w", newline="") as fh:
    wr = csv.writer(fh)
    wr.writerow(["ebird_code", "Species", "common_name", "n_boxes"])
    for s in sorted(sp):
        wr.writerow([sp[s]["code"], s, sp[s]["CommonName"], n_box.get(s, 0)])
species = {r["code"]: {"sci_ioc": s, "common": r["CommonName"]} for s, r in sp.items()}
man = {"version": "v1", "window_seconds": WIN, "min_overlap": MIN_OVERLAP, "audio_root": f"{GS}/audio_32k",
       "label_sets": ["expert"], "species": species, "windows": wins}
json.dump(man, open(d / "a2o_eval_manifest.json", "w"))
lab = sum(bool(w["labels"]["expert"]) for w in wins)
print(f"test: {len(test)} recordings, {sum(dur.values()) / 3600:.2f} h; test_5s: {len(test5)} windows, {lab} with a bird label;"
      f" species with boxes: {sum(v > 0 for v in n_box.values())} of {len(sp)} in species.csv; boxes {sum(n_box.values())}")
