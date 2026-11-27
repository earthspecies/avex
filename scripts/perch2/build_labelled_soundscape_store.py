# ruff: noqa: E501
"""Build a training store of HUMAN strongly-labelled windows from alp-data datasets (CPU job).

Same store format as build_soundscape_pseudolabels.py, so training reads it through `ss_store`:
  audio.npy (N, 320000) int16, 10 s windows at 32 kHz; probs.npy (N, 2, K) float16 with 1.0 where a species is
  annotated in that 5 s half; source.npy (N,) index into meta["datasets"]; meta.json (species = column names).
Windows: per recording, up to MAX_PER_REC windows that contain at least one annotated species of the label universe,
plus (EMPTY_FRAC of the time) one window without any annotation. Recordings whose chosen windows touch an event of
unknown / out-of-universe species are still used; such species are simply not labelled (they count as negatives in
`replace` mode - a known limitation, stated in the README of the run that uses the store).
Species names are mapped to GBIF canonical names when the dataset does not already use them.

Usage: python build_labelled_soundscape_store.py <out name> <label universe json> <dataset[:split]> [...]
  label universe: JSON list / {"species": [...]} / a run's multihead_label_maps.json
Env: MAX_WINDOWS (default 20000), MAX_PER_REC (8), EMPTY_FRAC (0.25), THREADS (8), MAX_REC_SECONDS (1800)
"""

from __future__ import annotations

import json
import os
import random
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from alp_data.dataset import DatasetConfig, dataset_from_config
from alp_data.discover import GBIFConverter

import avex.data.dataset  # noqa: F401  (registers transforms / vendored datasets)

SR, WIN, HALF = 32000, 320000, 160000
out_name, universe_fp, specs = sys.argv[1], sys.argv[2], sys.argv[3:]
OUT = Path(os.path.expanduser(f"~/esp-data-dev/perch2/soundscape_pseudo/{out_name}"))
OUT.mkdir(parents=True, exist_ok=True)
MAX_WINDOWS = int(os.environ.get("MAX_WINDOWS", "20000"))
MAX_PER_REC = int(os.environ.get("MAX_PER_REC", "8"))
EMPTY_FRAC = float(os.environ.get("EMPTY_FRAC", "0.25"))
MAX_REC = float(os.environ.get("MAX_REC_SECONDS", "1800"))
u = json.load(open(universe_fp))
u = u.get("species", u) if isinstance(u, dict) else u
universe = set(u.keys() if isinstance(u, dict) else u)
conv = GBIFConverter()
canon_cache: dict[str, str] = {}


def canon(name: str) -> str:
    if name not in canon_cache:
        try:
            info, ok = conv(name)
            canon_cache[name] = info["canonicalName"] if ok and name not in universe else name
        except Exception:  # noqa: BLE001
            canon_cache[name] = name
    return canon_cache[name]


rng = random.Random(0)
plan = []  # (dataset index, ds, row index, start seconds, [(begin, end, species)])
stats = Counter()
names = []
for di, spec in enumerate(specs):
    name, _, split = spec.partition(":")
    names.append(spec)
    ds, _ = dataset_from_config(DatasetConfig(dataset_name=name, split=split or "all", sample_rate=SR))
    df = ds._data._df if hasattr(ds._data, "_df") else ds._data
    df = df.collect() if isinstance(df, pl.LazyFrame) else df
    df = df.to_pandas() if hasattr(df, "to_pandas") else pd.DataFrame(df)
    dur_col = next((c for c in ("audio_duration", "duration", "duration_s", "length") if c in df.columns), None)
    print(f"{spec}: {len(df)} recordings; columns {list(df.columns)[:14]}; duration column {dur_col}", flush=True)
    for i, raw in enumerate(df["selection_table"].tolist()):
        if not isinstance(raw, str) or not raw.strip():
            continue
        try:
            st = pd.read_csv(StringIO(raw), sep="\t")
        except Exception:  # noqa: BLE001
            stats["bad_table"] += 1
            continue
        if "Species" not in st.columns:
            stats["no_species_col"] += 1
            continue
        ev = [
            (float(b), float(e), canon(str(s)))
            for b, e, s in zip(st["Begin Time (s)"], st["End Time (s)"], st["Species"], strict=False)
            if str(s) not in ("nan", "Unknown", "")
        ]
        known = [x for x in ev if x[2] in universe]
        stats[f"{spec} events"] += len(ev)
        stats[f"{spec} events in universe"] += len(known)
        if not known:
            continue
        dur = (
            float(df[dur_col].iloc[i]) if dur_col and pd.notna(df[dur_col].iloc[i]) else max(e for _, e, _ in ev) + 1.0
        )
        dur = min(dur, MAX_REC)
        starts = sorted({max(0.0, min(max(0.0, dur - 10.0), 10.0 * int(b // 10))) for b, _, _ in known if b < dur})
        rng.shuffle(starts)
        for s0 in starts[:MAX_PER_REC]:
            plan.append((di, ds, i, s0, ev))
        if rng.random() < EMPTY_FRAC and dur > 20:
            busy = {int(b // 10) for b, e, _ in ev} | {int(e // 10) for b, e, _ in ev}
            free = [k for k in range(int(dur // 10)) if k not in busy]
            if free:
                plan.append((di, ds, i, 10.0 * rng.choice(free), ev))
                stats["empty windows"] += 1
rng.shuffle(plan)
plan = plan[:MAX_WINDOWS]
n = len(plan)
print(f"planned {n} windows from {len({(p[0], p[2]) for p in plan})} recordings; {dict(stats)}", flush=True)
species = sorted({s for p in plan for b, e, s in p[4] if s in universe and b < p[3] + 10 and e > p[3]})
col = {s: k for k, s in enumerate(species)}
audio = np.lib.format.open_memmap(OUT / "audio.npy", mode="w+", dtype=np.int16, shape=(n, WIN))
probs = np.zeros((n, 2, len(species)), dtype=np.float16)
source = np.zeros(n, dtype=np.int16)
ok = np.zeros(n, dtype=bool)


def fetch(k: int) -> None:
    di, ds, i, s0, ev = plan[k]
    try:
        a = np.asarray(ds[i]["audio"], dtype=np.float32)
        a = a.mean(0) if a.ndim == 2 and a.shape[0] < a.shape[1] else (a.mean(1) if a.ndim == 2 else a)
        seg = a[int(s0 * SR) : int(s0 * SR) + WIN]
        if seg.size < SR:
            return
        seg = np.pad(seg, (0, WIN - seg.size))
        audio[k] = (np.clip(seg, -1.0, 1.0) * 32767.0).astype(np.int16)
        for h in range(2):
            t0 = s0 + 5.0 * h
            for b, e, s in ev:
                if s in col and min(e, t0 + 5.0) - max(b, t0) >= min(0.25, 0.5 * (e - b)):
                    probs[k, h, col[s]] = 1.0
        source[k] = di
        ok[k] = True
    except Exception as exc:  # noqa: BLE001
        print("read failed:", names[di], i, repr(exc)[:120], flush=True)


with ThreadPoolExecutor(int(os.environ.get("THREADS", "8"))) as pool:
    for j, _ in enumerate(pool.map(fetch, range(n))):
        if (j + 1) % 1000 == 0:
            print(f"{j + 1}/{n} windows", flush=True)
audio.flush()
keep = np.flatnonzero(ok)
if len(keep) < n:  # compact (drops unreadable windows)
    tmp = np.lib.format.open_memmap(OUT / "audio.tmp.npy", mode="w+", dtype=np.int16, shape=(len(keep), WIN))
    for a, b in enumerate(keep):
        tmp[a] = audio[b]
    tmp.flush()
    del audio, tmp
    os.replace(OUT / "audio.tmp.npy", OUT / "audio.npy")
    probs, source = probs[keep], source[keep]
np.save(OUT / "probs.npy", probs)
np.save(OUT / "truth.npy", (probs > 0).astype(np.uint8))
np.save(OUT / "source.npy", source)
lab_per = (probs.reshape(len(probs), -1, len(species)).max(1) > 0).sum(1)
per_ds = {names[d]: int((source == d).sum()) for d in range(len(names))}
top = Counter({s: int((probs[:, :, c] > 0).any(1).sum()) for s, c in col.items()}).most_common(15)
json.dump(
    {
        "species": species,
        "teachers": ["human annotations"],
        "datasets": names,
        "n_windows": int(len(probs)),
        "windows_per_dataset": per_ds,
        "empty_windows": int((lab_per == 0).sum()),
        "mean_species_per_window": float(lab_per.mean()),
        "universe": universe_fp,
        "stats": dict(stats),
    },
    open(OUT / "meta.json", "w"),
    indent=1,
)
print(
    f"wrote {OUT}: {len(probs)} windows, {len(species)} species, per dataset {per_ds}, empty {int((lab_per == 0).sum())}, "
    f"mean species/window {lab_per.mean():.2f}; most frequent {top}"
)
