"""Label a soundscape store with the BirdCODE frame detector (teacher = EarthSpeciesProject/sed-birdcode).

Runs in the sound-event-detection repo's environment (see jobs/perch2/birdcode_soundscape_labels.sh).
Reads  ~/esp-data-dev/perch2/soundscape_pseudo/<src>/audio.npy  ((N, 320000) int16, 10 s windows, 32 kHz)
Writes ~/esp-data-dev/perch2/soundscape_pseudo/<out>/{audio.npy -> symlink, probs.npy, meta.json}
  probs.npy (N, 2, K) float16: per 5 s half, the max frame probability of each kept class.
  Kept classes: BirdCODE labels whose probability reaches KEEP_MIN (default 0.05) somewhere in the pool.
  meta.json "species": the kept class names (GBIF-style scientific names; the training collater maps
  them onto the run's label space by name and ignores names it does not know).
If <src> has truth.npy (annotations, measurement only) the pseudolabel quality is reported on the
species both label sets share, in the same form as build_soundscape_pseudolabels.py.

Usage: python birdcode_soundscape_labels.py <src store> <out store>
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from sound_event_detection.models import FrameDetector

ROOT = Path(os.path.expanduser("~/esp-data-dev/perch2/soundscape_pseudo"))
src, out = ROOT / sys.argv[1], ROOT / sys.argv[2]
KEEP_MIN = float(os.environ.get("KEEP_MIN", "0.05"))
BS = int(os.environ.get("BC_BATCH", "64"))
out.mkdir(parents=True, exist_ok=True)
audio = np.load(src / "audio.npy", mmap_mode="r")
n = int(os.environ.get("BC_MAX", "0")) or len(audio)
model = FrameDetector.from_hf_hub("EarthSpeciesProject/sed-birdcode").eval().to("cuda")
print("model loaded; sample rate", getattr(model, "sample_rate", "?"), "| windows:", n, flush=True)

names: list[str] | None = None
half = None  # (n, 2, C) float16, allocated once the class count is known
t0 = time.time()
for s in range(0, n, BS):
    wav = np.ascontiguousarray(audio[s : s + BS][: n - s]).astype(np.float32) / 32768.0
    with torch.no_grad():
        res = model.run(wav, batch_size=BS, overlap=0.5)
    p = res.predictions
    p = p.detach().float().cpu().numpy() if torch.is_tensor(p) else np.asarray(p, dtype=np.float32)
    if names is None:
        names = [str(c) for c in res.class_names]
        half = np.zeros((n, 2, len(names)), dtype=np.float16)  # max frame probability per half
        pool = np.zeros((n, 2, len(names)), dtype=np.float16)  # BirdCODE's clip pooling: sum(p^2) / sum(p)
        print(
            f"output {p.shape}, frame rate {res.frame_rate}, classes {len(names)}, "
            f"value range {float(p.min()):.3f}..{float(p.max()):.3f}; first labels {names[:5]}",
            flush=True,
        )
    mid = p.shape[1] // 2
    half[s : s + len(p), 0] = p[:, :mid].max(1)
    half[s : s + len(p), 1] = p[:, mid:].max(1)
    for h, seg in enumerate((p[:, :mid], p[:, mid:])):
        pool[s : s + len(p), h] = (seg**2).sum(1) / np.maximum(seg.sum(1), 1e-6)
    if (s // BS) % 20 == 0:
        print(f"{s + len(p)}/{n} windows, {time.time() - t0:.0f}s", flush=True)

peak = half.reshape(-1, half.shape[-1]).max(0)
keep = np.flatnonzero(peak >= KEEP_MIN)
species = [names[c] for c in keep]
probs_max = np.ascontiguousarray(half[:, :, keep])
probs = np.ascontiguousarray(pool[:, :, keep])
# probs.npy (what training reads) = the pooled clip probability, as the model's clip head was trained;
# probs_max.npy = max frame probability (more sensitive). POOL=max swaps them.
if os.environ.get("POOL", "pooled") == "max":
    probs, probs_max = probs_max, probs
np.save(out / "probs.npy", probs)
np.save(out / "probs_alt.npy", probs_max)
if not (out / "audio.npy").exists():
    os.symlink(os.path.relpath(os.path.realpath(src / "audio.npy"), out), out / "audio.npy")
flat = probs.reshape(-1, len(species)).astype(np.float32)
print(f"kept {len(species)} of {len(names)} classes (peak >= {KEEP_MIN})")
print(
    "teacher label density: halves with max prob >= 0.5:",
    float((flat.max(1) >= 0.5).mean()),
    "| >= 0.1:",
    float((flat.max(1) >= 0.1).mean()),
    "| mean labels/half at 0.5:",
    float((flat >= 0.5).sum(1).mean()),
    flush=True,
)

report: dict = {}
if (src / "truth.npy").exists() and len(np.load(src / "truth.npy", mmap_mode="r")) == n:
    truth = np.load(src / "truth.npy").reshape(-1, np.load(src / "truth.npy", mmap_mode="r").shape[-1])
    unknown = np.load(src / "unknown.npy").reshape(-1) if (src / "unknown.npy").exists() else np.zeros(len(truth), bool)
    ref_species = json.load(open(src / "meta.json"))["species"]
    col = {s: i for i, s in enumerate(species)}
    ok = ~unknown
    y = truth[ok].astype(np.float32)
    p = np.zeros_like(y)
    shared = [i for i, s in enumerate(ref_species) if s in col]
    for i in shared:
        p[:, i] = flat[ok][:, col[ref_species[i]]]
    present = [c for c in range(y.shape[1]) if y[:, c].sum() >= 5]
    alt = probs_max.reshape(-1, len(species)).astype(np.float32)[ok]
    print(
        "cmAP of the alternative pooling (probs_alt.npy):",
        float(
            np.mean(
                [
                    average_precision_score(
                        y[:, c], alt[:, col[ref_species[c]]] if ref_species[c] in col else np.zeros(len(y))
                    )
                    for c in present
                ]
            )
        ),
    )
    ap = {ref_species[c]: float(average_precision_score(y[:, c], p[:, c])) for c in present}
    report = {
        "halves_scored": int(ok.sum()),
        "species_with_5_positives": len(present),
        "annotated_species_missing_from_birdcode_kept": [ref_species[c] for c in present if ref_species[c] not in col],
        "cmAP": float(np.mean(list(ap.values()))) if ap else None,
        "thresholds": {},
    }
    for thr in (0.1, 0.2, 0.3, 0.5, 0.7):
        hit = p >= thr
        tp = float((hit & (y > 0)).sum())
        report["thresholds"][str(thr)] = {
            "precision": tp / max(1.0, float(hit.sum())),
            "recall": tp / max(1.0, float(y.sum())),
            "labels_per_half": float(hit.sum(1).mean()),
        }
    report["per_species_AP"] = dict(sorted(ap.items(), key=lambda kv: kv[1]))
    print("PSEUDOLABEL QUALITY", json.dumps({k: v for k, v in report.items() if k != "per_species_AP"}, indent=1))
    print(
        "worst / best species AP:",
        list(report["per_species_AP"].items())[:5],
        list(report["per_species_AP"].items())[-5:],
    )
json.dump(
    {
        "species": species,
        "teachers": ["EarthSpeciesProject/sed-birdcode"],
        "source_store": str(src),
        "n_windows": n,
        "keep_min": KEEP_MIN,
        "quality": report,
    },
    open(out / "meta.json", "w"),
    indent=1,
)
print("wrote", out)
