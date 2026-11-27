# ruff: noqa: E501
"""Convert BirdCODE detection shards (AudioProtoPNet final_apn_clip_pseudo_ensA_040, thr 0.40,
merge 0.25, NMS 0.80, geo filter) into one parquet of per-recording events for training.

Input : shard_NNNN.npz with ``file_ids`` and ``table_i`` (TSV: Begin Time (s), End Time (s),
        Species, Score) for xeno-canto and iNaturalist.
Output: parquet with one row per recording that has >=1 detection:
        key (``xc:<xc_id>`` or ``inat:<stem of originals_path>``), begin, end, species, score
        (lists, time-sorted). The join keys follow the BirdCODE notes: XC id from ``XC(\\d+)``
        in the file id; iNaturalist file id minus ``audio/`` prefix and extension.
"""

from __future__ import annotations

import glob
import json
import os
import re
import sys
from collections import Counter

import numpy as np
import polars as pl

SOURCES = {
    "xc": os.path.expanduser("~/bc_investigate/bc_scratch40/shards"),
    "inat": os.path.expanduser("~/bc_investigate/bc_scratch_inat/shards"),
}
OUT_DIR = os.path.expanduser("~/esp-data-dev/perch2/birdcode_pseudolabels/birdcode_thr040")
FLUSH_EVERY = 25  # shards per parquet part: keeps peak memory at a few hundred MB
XC_RE = re.compile(r"XC(\d+)")


def key_for(src: str, file_id: str) -> str | None:
    if src == "xc":
        m = XC_RE.search(file_id.rsplit("/", 1)[-1]) or XC_RE.search(file_id)
        return f"xc:{int(m.group(1))}" if m else None
    stem = file_id[len("audio/") :] if file_id.startswith("audio/") else file_id
    return "inat:" + os.path.splitext(stem)[0]


SCHEMA = {
    "key": pl.Utf8,
    "begin": pl.List(pl.Float32),
    "end": pl.List(pl.Float32),
    "species": pl.List(pl.Utf8),
    "score": pl.List(pl.Float32),
}


def new_rows() -> dict:
    return {k: [] for k in SCHEMA}


def flush(rows: dict, src: str, part: int) -> None:
    if rows["key"]:
        pl.DataFrame(rows, schema=SCHEMA).write_parquet(f"{OUT_DIR}/{src}_{part:04d}.parquet", compression="zstd")


os.makedirs(OUT_DIR, exist_ok=True)
for old_part in glob.glob(f"{OUT_DIR}/*.parquet"):
    os.remove(old_part)
stats = Counter()
species_counts: Counter = Counter()
seen_keys: set[str] = set()
for src, folder in SOURCES.items():
    shards = sorted(glob.glob(f"{folder}/shard_*.npz"))
    rows = new_rows()
    for si, path in enumerate(shards):
        z = np.load(path, allow_pickle=True)
        for i, fid in enumerate(z["file_ids"]):
            stats[f"{src}_files"] += 1
            key = key_for(src, str(fid))
            if key is None:
                stats[f"{src}_no_key"] += 1
                continue
            if key in seen_keys:
                stats[f"{src}_duplicate_key"] += 1
                continue
            lines = str(z[f"table_{i}"][0]).split("\n")[1:]
            ev = []
            for line in lines:
                parts = line.split("\t")
                if len(parts) == 4:
                    ev.append((float(parts[0]), float(parts[1]), parts[2], float(parts[3])))
            if not ev:
                stats[f"{src}_files_no_events"] += 1
                continue
            ev.sort()
            seen_keys.add(key)
            rows["key"].append(key)
            rows["begin"].append([e[0] for e in ev])
            rows["end"].append([e[1] for e in ev])
            rows["species"].append([e[2] for e in ev])
            rows["score"].append([e[3] for e in ev])
            stats[f"{src}_events"] += len(ev)
            species_counts.update(e[2] for e in ev)
        del z
        if (si + 1) % FLUSH_EVERY == 0 or si == len(shards) - 1:
            flush(rows, src, si // FLUSH_EVERY)
            rows = new_rows()
            print(src, si + 1, len(shards), dict(stats), flush=True)

print("wrote parts to", OUT_DIR, "recordings with events:", len(seen_keys))
print("stats", dict(stats))
print("distinct species", len(species_counts))

if len(sys.argv) > 1:  # optional: our species label map, to report name-match coverage
    label_map = json.load(open(sys.argv[1]))
    matched = {s: c for s, c in species_counts.items() if s in label_map}
    missing = {s: c for s, c in species_counts.items() if s not in label_map}
    tot = sum(species_counts.values())
    print(
        f"species matched to label map: {len(matched)}/{len(species_counts)}; events matched: {sum(matched.values())}/{tot} = {sum(matched.values()) / tot:.4f}"
    )
    print("top unmatched:", sorted(missing.items(), key=lambda kv: -kv[1])[:40])
