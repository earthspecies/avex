"""Pseudolabel unlabelled soundscapes with an ensemble of fast-mode models (teacher step).

Source: Dartmouth Avian Soundscapes (10-minute forest recordings). Its annotations are NOT
used for the pseudolabels; they are only used afterwards to measure how good the pseudolabels
are. By default the recordings come from the ``holdout`` third of the sites, which never
overlaps the sites of the evaluation windows scored in every run (``dev``), so a gain on the
Dartmouth score is not a same-site effect. ``SS_SUBSET=dev`` builds the transductive variant
(same sites as the evaluation windows).

Store written to ``~/esp-data-dev/perch2/soundscape_pseudo/<name>/``:
  audio.npy    (N, 320000) int16   non-overlapping 10 s windows at 32 kHz
  probs.npy    (N, 2, C)   float16 mean teacher sigmoid per 5 s half
  truth.npy    (N, 2, C)   uint8   annotated species per half (measurement only)
  unknown.npy  (N, 2)      bool    half touches an "Unknown" annotation
  meta.json    species (column order), teachers, recordings, quality report

Usage (GPU job): python build_soundscape_pseudolabels.py <name> <run_dir> [<run_dir> ...]
Env: SS_SUBSET=holdout|dev, SS_MAX_RECS (default all), SS_THREADS (default 16).
Memory: audio is written recording by recording into a memory-mapped file.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import soundfile as sf
import torch
import yaml
from alp_data.dataset import DatasetConfig, dataset_from_config
from alp_data.io import filesystem_from_path
from sklearn.metrics import average_precision_score

import avex.data.dataset  # noqa: F401  (registers the custom data transforms used by the run configs)
import avex.data.multihead_targets  # noqa: F401
from avex.configs import RunConfig
from avex.models.get_model import get_model

ROOT = "gs://esp-data-ingestion/dartmouth-avian-soundscapes/v0.1.0"
SR, WIN10, HALF = 32000, 320000, 160000
MIN_OVERLAP = 0.25
name, teachers = sys.argv[1], [Path(p) for p in sys.argv[2:]]
SUBSET = os.environ.get("SS_SUBSET", "holdout")
# SS_SOURCE=audioset: a random sample of SS_N AudioSet clips (10 s each) instead of Dartmouth -
# a diverse, mostly bird-free pool; there are no species annotations to score the labels against.
SOURCE = os.environ.get("SS_SOURCE", "dartmouth")
N_CLIPS = int(os.environ.get("SS_N", "24000"))
MAX_RECS = int(os.environ.get("SS_MAX_RECS", "0"))
OUT = Path(os.path.expanduser(f"~/esp-data-dev/perch2/soundscape_pseudo/{name}"))
OUT.mkdir(parents=True, exist_ok=True)


def latest(run: Path) -> Path:
    return run if (run / "config.yml").exists() else sorted(p for p in run.iterdir() if (p / "config.yml").exists())[-1]


teachers = [latest(t) for t in teachers]
species_map: dict[str, int] = json.load(open(teachers[0] / "multihead_label_maps.json"))["species"]
for t in teachers[1:]:
    assert json.load(open(t / "multihead_label_maps.json"))["species"] == species_map, f"label map differs: {t}"
C = len(species_map)
species = [s for s, _ in sorted(species_map.items(), key=lambda kv: kv[1])]

# ------------------------------------------------------------------ recordings
if SOURCE == "audioset":
    ds, _ = dataset_from_config(DatasetConfig(dataset_name="audioset", version="0.2.0", split="train", sample_rate=SR))
    import random as _random

    picks = sorted(_random.Random(0).sample(range(len(ds)), N_CLIPS))
else:
    ds, _ = dataset_from_config(DatasetConfig(dataset_name="dartmouth_avian_soundscapes", split="all", sample_rate=SR))
df = ds._data._df
if isinstance(df, pl.LazyFrame):
    df = df.collect()
if not isinstance(df, pl.DataFrame):
    df = pl.from_pandas(df)
recs = (
    [{"path": f"audioset:{i}", "dur": 10.0, "site": "audioset", "events": [], "index": i} for i in picks]
    if SOURCE == "audioset"
    else []
)
for row in [] if SOURCE == "audioset" else df.iter_rows(named=True):
    if not row.get("32khz_path"):
        continue
    site = str(row.get("site_id") or row.get("park_id") or row["fn"])
    subset = "holdout" if int(hashlib.md5(site.encode()).hexdigest(), 16) % 3 == 0 else "dev"
    if subset != SUBSET:
        continue
    events = []
    raw = row.get("selection_table")
    if isinstance(raw, str) and raw.strip():
        st = pd.read_csv(StringIO(raw), sep="\t")
        events = [
            (float(b), float(e), str(sp))
            for b, e, sp in zip(st["Begin Time (s)"], st["End Time (s)"], st["Species"], strict=True)
        ]
    recs.append(
        {"path": f"{ROOT}/{row['32khz_path']}", "dur": float(row["audio_duration"]), "site": site, "events": events}
    )
recs.sort(key=lambda r: r["path"])
if MAX_RECS:
    recs = recs[:MAX_RECS]
offsets, n = [], 0
for r in recs:
    offsets.append(n)
    n += int(r["dur"] * SR) // WIN10
print(
    f"subset {SUBSET}: {len(recs)} recordings, {len({r['site'] for r in recs})} sites, {n} ten-second windows",
    flush=True,
)

# ------------------------------------------------------------------ audio + annotations
REUSE = (OUT / "audio.npy").exists() and np.load(OUT / "audio.npy", mmap_mode="r").shape == (n, WIN10)
audio = (
    np.load(OUT / "audio.npy", mmap_mode="r")
    if REUSE
    else np.lib.format.open_memmap(OUT / "audio.npy", mode="w+", dtype=np.int16, shape=(n, WIN10))
)
print("audio store:", "reused" if REUSE else "new", flush=True)
truth = np.zeros((n, 2, C), dtype=np.uint8)
unknown = np.zeros((n, 2), dtype=bool)
other = np.zeros((n, 2), dtype=bool)  # an annotated species outside the teacher's classes
fs = filesystem_from_path(ROOT)


def fetch(i: int) -> int:
    r = recs[i]
    k = int(r["dur"] * SR) // WIN10
    try:
        if REUSE:
            raise StopIteration
        if SOURCE == "audioset":
            a = np.asarray(ds[r["index"]]["audio"], dtype=np.float32)
            a = a.mean(0) if a.ndim == 2 and a.shape[0] < a.shape[1] else (a.mean(1) if a.ndim == 2 else a)
            a = np.pad(a[:WIN10], (0, max(0, WIN10 - a.size)))
            mono = (np.clip(a, -1.0, 1.0) * 32767.0).astype(np.int16)
        else:
            with fs.open(r["path"], "rb") as fh:
                wav, rate = sf.read(io.BytesIO(fh.read()), dtype="int16", always_2d=True)
            assert rate == SR, rate
            mono = wav[:, 0] if wav.shape[1] == 1 else wav.astype(np.int32).mean(1).astype(np.int16)
        k = min(k, mono.size // WIN10)
        audio[offsets[i] : offsets[i] + k] = mono[: k * WIN10].reshape(k, WIN10)
    except StopIteration:
        pass
    except Exception as exc:  # noqa: BLE001
        print("read failed:", r["path"], repr(exc)[:120], flush=True)
        return 0
    for w in range(k):
        for h in range(2):
            t0 = w * 10.0 + h * 5.0
            for b, e, sp in r["events"]:
                ov = min(e, t0 + 5.0) - max(b, t0)
                if ov > 0 and ov >= min(MIN_OVERLAP, 0.5 * (e - b)):
                    if sp == "Unknown":
                        unknown[offsets[i] + w, h] = True
                    elif sp in species_map:
                        truth[offsets[i] + w, h, species_map[sp]] = 1
                    else:
                        other[offsets[i] + w, h] = True
    return k


t0 = time.time()
with ThreadPoolExecutor(int(os.environ.get("SS_THREADS", "16"))) as pool:
    got = 0
    for j, k in enumerate(pool.map(fetch, range(len(recs)))):
        got += k
        if (j + 1) % 50 == 0:
            print(f"audio {j + 1}/{len(recs)} recordings, {got} windows, {time.time() - t0:.0f}s", flush=True)
if not REUSE:
    audio.flush()
np.save(OUT / "truth.npy", truth)
np.save(OUT / "unknown.npy", unknown)

# ------------------------------------------------------------------ teachers
dev = torch.device("cuda")
probs = np.zeros((n, 2, C), dtype=np.float32)
for t in teachers:
    raw_cfg = yaml.safe_load(open(t / "config.yml"))
    raw_cfg["model_spec"]["device"] = "cuda"
    cfg = RunConfig.model_validate(raw_cfg)
    (cfg.model_spec.extra_config or {}).get("multihead", {})["compile_backbone"] = False
    model = get_model(cfg.model_spec, num_classes=C).to(dev)
    state = torch.load(t / os.environ.get("SS_CKPT", "final_model.pt"), map_location="cpu", weights_only=False)
    state = state.get("model_state_dict", state)
    model.load_state_dict({k.removeprefix("module."): v for k, v in state.items()}, strict=False)
    model.eval()
    t1 = time.time()
    with torch.no_grad():
        for s in range(0, n, 128):
            wav = torch.from_numpy(np.ascontiguousarray(audio[s : s + 128])).to(dev).float() / 32767.0
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logit = model(wav.reshape(-1, HALF))["species"]
            probs[s : s + wav.size(0)] += torch.sigmoid(logit.float()).reshape(wav.size(0), 2, C).cpu().numpy()
    print(f"teacher {t.parent.name}: {time.time() - t1:.0f}s", flush=True)
    del model
probs /= len(teachers)
np.save(OUT / "probs.npy", probs.astype(np.float16))

# ------------------------------------------------------------------ pseudolabel quality (annotations used ONLY here)
ok = ~unknown.reshape(-1)
p, y = probs.reshape(-1, C)[ok], truth.reshape(-1, C)[ok]
print(
    "teacher label density: halves with max prob >= 0.5:",
    float((p.max(1) >= 0.5).mean()),
    "| >= 0.1:",
    float((p.max(1) >= 0.1).mean()),
    "| mean labels/half at 0.5:",
    float((p >= 0.5).sum(1).mean()),
    flush=True,
)
present = np.flatnonzero(y.sum(0) >= 5)
ap = {species[c]: float(average_precision_score(y[:, c], p[:, c])) for c in present}
report = {
    "halves_scored": int(ok.sum()),
    "species_with_5_positives": int(len(present)),
    "cmAP": float(np.mean(list(ap.values()))) if ap else None,
    "positives_per_half": float(y.sum(1).mean()),
    "halves_with_any_positive": float((y.sum(1) > 0).mean()),
    "halves_with_other_species_only": float((other.reshape(-1)[ok] & (y.sum(1) == 0)).mean()),
    "thresholds": {},
}
for thr in (0.1, 0.2, 0.3, 0.5, 0.7):
    hit = p >= thr
    tp = float((hit & (y > 0)).sum())
    report["thresholds"][str(thr)] = {
        "precision": tp / max(1.0, float(hit.sum())),
        "recall": tp / max(1.0, float(y.sum())),
        "labels_per_half": float(hit.sum(1).mean()),
        "halves_with_a_label": float(hit.any(1).mean()),
    }
report["per_species_AP"] = dict(sorted(ap.items(), key=lambda kv: kv[1]))
json.dump(
    {
        "species": species,
        "teachers": [str(t) for t in teachers],
        "subset": SUBSET,
        "n_windows": int(n),
        "recordings": len(recs),
        "sites": sorted({r["site"] for r in recs}),
        "quality": report,
    },
    open(OUT / "meta.json", "w"),
    indent=1,
)
print("PSEUDOLABEL QUALITY", json.dumps({k: v for k, v in report.items() if k != "per_species_AP"}, indent=1))
print(
    "worst / best species AP:", list(report["per_species_AP"].items())[:5], list(report["per_species_AP"].items())[-5:]
)
print("wrote", OUT)
