"""Build a small, fixed evaluation manifest from the Dartmouth Avian Soundscapes dataset.

The dataset is 1,302 ten-minute forest soundscapes (eastern North America) with ~183k expert
time-stamped annotations of 96 bird species. Scoring all of it in every fast run would be far
too slow, so this writes a manifest of 5-second windows that the evaluation reads with range
requests (one window = 320 kB):

* sites are split into ``dev`` (two thirds; scored in every run) and ``holdout`` (one third;
  never used for selecting settings, scored on demand for final checks);
* per subset, up to ``PER_SPECIES`` windows per species (rarest species first, each window placed
  at random around one annotated event) plus ``N_EMPTY`` windows without any annotation;
* a window's labels are all species with an annotated event overlapping it by >= 0.25 s (or half
  the event if shorter); windows touching an "Unknown" annotation are not used.

Output: configs/data_configs/perch2/dartmouth_eval_manifest.json. CPU only, metadata only.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict
from io import StringIO

import pandas as pd
import polars as pl
from alp_data.dataset import DatasetConfig, dataset_from_config

OUT = "configs/data_configs/perch2/dartmouth_eval_manifest.json"
ROOT = "gs://esp-data-ingestion/dartmouth-avian-soundscapes/v0.1.0"
WIN, PER_SPECIES, N_EMPTY, MIN_OVERLAP = 5.0, 30, 300, 0.25

ds, _ = dataset_from_config(DatasetConfig(dataset_name="dartmouth_avian_soundscapes", split="all", sample_rate=32000))
df = ds._data._df
if isinstance(df, pl.LazyFrame):
    df = df.collect()
if not isinstance(df, pl.DataFrame):
    df = pl.from_pandas(df)
print("recordings:", len(df), "| columns:", df.columns)

recs = []
for row in df.iter_rows(named=True):
    if not row.get("32khz_path"):
        continue
    site = str(row.get("site_id") or row.get("park_id") or row["fn"])
    subset = "holdout" if int(hashlib.md5(site.encode()).hexdigest(), 16) % 3 == 0 else "dev"
    events = []
    raw = row.get("selection_table")
    if isinstance(raw, str) and raw.strip():
        st = pd.read_csv(StringIO(raw), sep="\t")
        for b, e, sp in zip(st["Begin Time (s)"], st["End Time (s)"], st["Species"], strict=True):
            events.append((float(b), float(e), str(sp)))
    recs.append(
        {
            "path": f"{ROOT}/{row['32khz_path']}",
            "dur": float(row["audio_duration"]),
            "site": site,
            "subset": subset,
            "sub": row.get("subdataset"),
            "events": events,
        }
    )
print(
    "usable recordings:",
    len(recs),
    "| by subset:",
    Counter(r["subset"] for r in recs),
    "| sites:",
    len({r["site"] for r in recs}),
    "| events:",
    sum(len(r["events"]) for r in recs),
)


def labels_in(rec: dict, t0: float) -> tuple[list[str], bool]:
    t1 = t0 + WIN
    found, unknown = set(), False
    for b, e, sp in rec["events"]:
        ov = min(e, t1) - max(b, t0)
        if ov >= min(MIN_OVERLAP, 0.5 * (e - b)) and ov > 0:
            if sp == "Unknown":
                unknown = True
            else:
                found.add(sp)
    return sorted(found), unknown


segments = []
for subset in ("dev", "holdout"):
    rng = random.Random(0 if subset == "dev" else 1)
    pool = [r for r in recs if r["subset"] == subset]
    by_species = defaultdict(list)
    for ri, r in enumerate(pool):
        for ei, (_, _, sp) in enumerate(r["events"]):
            if sp != "Unknown":
                by_species[sp].append((ri, ei))
    have: Counter = Counter()
    chosen = []
    for sp in sorted(by_species, key=lambda s: len(by_species[s])):  # rarest first
        cands = by_species[sp][:]
        rng.shuffle(cands)
        for ri, ei in cands:
            if have[sp] >= PER_SPECIES:
                break
            r = pool[ri]
            b, e, _ = r["events"][ei]
            c = (b + e) / 2
            lo, hi = max(0.0, c - WIN + 0.25), min(max(0.0, r["dur"] - WIN), max(0.0, c - 0.25))
            if hi < lo:
                continue
            t0 = round(rng.uniform(lo, hi), 2)
            labs, unknown = labels_in(r, t0)
            if unknown or sp not in labs:
                continue
            chosen.append({"path": r["path"], "start": t0, "labels": labs, "subset": subset, "site": r["site"]})
            have.update(labs)
    empties, tries = 0, 0
    while empties < N_EMPTY and tries < 200000:
        tries += 1
        r = rng.choice(pool)
        if r["dur"] <= WIN:
            continue
        t0 = round(rng.uniform(0, r["dur"] - WIN), 2)
        labs, unknown = labels_in(r, t0)
        if not labs and not unknown:
            chosen.append({"path": r["path"], "start": t0, "labels": [], "subset": subset, "site": r["site"]})
            empties += 1
    segments += chosen
    n_lab = [len(s["labels"]) for s in chosen]
    print(
        f"{subset}: {len(chosen)} windows ({empties} empty), {len(have)} species; "
        f"mean labels/window {sum(n_lab) / max(1, len(n_lab)):.2f}; species with <10 windows: "
        f"{sorted(sp for sp, c in have.items() if c < 10)}"
    )

species = sorted({sp for s in segments for sp in s["labels"]})
pow_species = set(json.load(open("configs/data_configs/perch2/fastmode_pow_species.json"))["species"])
heldout = set(json.load(open("configs/data_configs/perch2/fastmode_heldout_species.json"))["species"])
print(
    f"species in manifest: {len(species)}; also in POW: {len(set(species) & pow_species)}; "
    f"in the reserved unseen-species list: {len(set(species) & heldout)}"
)
json.dump({"root": ROOT, "window_seconds": WIN, "species": species, "segments": segments}, open(OUT, "w"))
print("wrote", OUT, "segments:", len(segments))
