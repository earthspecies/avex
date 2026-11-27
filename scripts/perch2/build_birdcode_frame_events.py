"""Turn BirdCODE *frame scores* (unthresholded detector output) into events at a LOWER threshold.

The released events use score >= 0.40. The frame-score shards hold, per recording, a
(frames x candidate classes) float16 matrix at ~7.6 frames/s, so any threshold can be applied
without re-running the detector. This writes parquet parts in the same schema as
build_birdcode_pseudolabels.py (key, begin, end, species, score), for use as
`pseudolabel_path` with `pseudolabel_min_score` set to the threshold under test.

Event rule: per class, consecutive frames with score >= THRESHOLD, runs separated by a gap of
<= MERGE_GAP seconds are merged; event score = max frame score. (The released pipeline also
applied NMS 0.80, which is not reproduced here; compare thr 0.40 from this script against the
released events before trusting lower thresholds.)

Usage: python build_birdcode_frame_events.py <threshold> [species_allowlist.json]
With an allowlist only those species are kept (small output for the fast benchmark).
"""

from __future__ import annotations

import io
import json
import os
import re
import sys
from collections import Counter

import numpy as np
import polars as pl

ROOT = "gs://sound-event-detection/large_scale_inference/final_apn_clip_pseudo_ensA_040"
THRESHOLD = float(sys.argv[1]) if len(sys.argv) > 1 else 0.2
ALLOW = None
TAG = f"thr{int(round(THRESHOLD * 100)):03d}"
if len(sys.argv) > 2 and sys.argv[2]:
    allow = json.load(open(sys.argv[2]))
    ALLOW = set(allow["species"] if isinstance(allow, dict) else allow)
    TAG += "_" + os.path.splitext(os.path.basename(sys.argv[2]))[0]
OUT_DIR = os.path.expanduser(f"~/esp-data-dev/perch2/birdcode_pseudolabels/birdcode_frames_{TAG}")
MERGE_GAP = 0.25
XC_RE = re.compile(r"XC(\d+)")
SCHEMA = {
    "key": pl.Utf8,
    "begin": pl.List(pl.Float32),
    "end": pl.List(pl.Float32),
    "species": pl.List(pl.Utf8),
    "score": pl.List(pl.Float32),
}


def key_for(src: str, file_id: str) -> str | None:
    if src == "xeno-canto":
        m = XC_RE.search(file_id.rsplit("/", 1)[-1]) or XC_RE.search(file_id)
        return f"xc:{int(m.group(1))}" if m else None
    stem = file_id[len("audio/") :] if file_id.startswith("audio/") else file_id
    return "inat:" + os.path.splitext(stem)[0]


def events_of(preds: np.ndarray, classes: np.ndarray, rate: float) -> list[tuple[float, float, str, float]]:
    out = []
    gap_frames = int(round(MERGE_GAP * rate))
    above = preds >= THRESHOLD
    for c in np.flatnonzero(above.any(axis=0)):
        name = str(classes[c])
        if ALLOW is not None and name not in ALLOW:
            continue
        frames = np.flatnonzero(above[:, c])
        start = prev = int(frames[0])
        for f in frames[1:].tolist() + [None]:
            if f is not None and f - prev <= gap_frames + 1:
                prev = f
                continue
            out.append((start / rate, (prev + 1) / rate, name, float(preds[start : prev + 1, c].max())))
            if f is not None:
                start = prev = f
    out.sort()
    return out


def do_shard(args: tuple[str, str, int]) -> dict:
    from alp_data.io import filesystem_from_path

    src, path, index = args
    fs = filesystem_from_path(ROOT)
    with fs.open(path, "rb") as fh:
        z = np.load(io.BytesIO(fh.read()), allow_pickle=True)
    rows = {k: [] for k in SCHEMA}
    stats = Counter()
    file_ids, rates = z["file_ids"], z["framerates"]
    for i, fid in enumerate(file_ids):
        stats["files"] += 1
        key = key_for(src, str(fid))
        if key is None or f"preds_{i}" not in z.files:
            stats["no_key_or_preds"] += 1
            continue
        preds = np.asarray(z[f"preds_{i}"], dtype=np.float32)
        if preds.ndim != 2 or preds.size == 0:
            continue
        ev = events_of(preds, z[f"classes_{i}"], float(rates[i]))
        if not ev:
            continue
        rows["key"].append(key)
        rows["begin"].append([e[0] for e in ev])
        rows["end"].append([e[1] for e in ev])
        rows["species"].append([e[2] for e in ev])
        rows["score"].append([e[3] for e in ev])
        stats["events"] += len(ev)
        stats["files_with_events"] += 1
    if rows["key"]:
        pl.DataFrame(rows, schema=SCHEMA).write_parquet(f"{OUT_DIR}/{src}_{index:04d}.parquet", compression="zstd")
    return dict(stats)


if __name__ == "__main__":
    from alp_data.io import filesystem_from_path

    os.makedirs(OUT_DIR, exist_ok=True)
    fs = filesystem_from_path(ROOT)
    jobs = []
    for src in ("xeno-canto", "inaturalist"):
        shards = sorted(p for p in fs.ls(f"{ROOT}/{src}/frame_based_predictions") if p.endswith(".npz"))
        jobs += [(src, p, i) for i, p in enumerate(shards)]
    print(
        f"threshold {THRESHOLD}, {len(jobs)} shards -> {OUT_DIR}; allowlist: {len(ALLOW) if ALLOW else 'none'}",
        flush=True,
    )
    # No multiprocessing.Pool: its semaphores live in /dev/shm, which systemd wipes when another
    # job of the same user ends on the node ("SemLock._rebuild ... FileNotFoundError", and the
    # pool then respawns workers forever). Plain subprocesses, one per slice of the shard list.
    if len(sys.argv) > 3 and "/" in sys.argv[3]:
        k, n = (int(x) for x in sys.argv[3].split("/"))
        total = Counter()
        mine = jobs[k::n]
        for i, job in enumerate(mine):
            total.update(do_shard(job))
            if (i + 1) % 20 == 0:
                print(f"part {k}/{n}: {i + 1}/{len(mine)} {dict(total)}", flush=True)
        print(f"part {k}/{n} done {dict(total)}", flush=True)
    else:
        import subprocess

        n = int(os.environ.get("FRAME_PROCS", "8"))
        procs = [
            subprocess.Popen(
                [sys.executable, __file__, sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "", f"{k}/{n}"]
            )
            for k in range(n)
        ]
        codes = [p.wait() for p in procs]
        print("done, exit codes", codes, flush=True)
        sys.exit(max(codes))
