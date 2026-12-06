# ruff: noqa: E501
"""Label a soundscape store with the XenoMAE xc-classifier (same output format as birdcode_soundscape_labels.py).

Runs in the bioacoustic-ssl venv (jobs/perch2/xenomae_env.sh); the model is the exported HF artifact.
Reads  ~/esp-data-dev/perch2/soundscape_pseudo/<src>/audio.npy  ((N, 320000) int16, 10 s windows, 32 kHz)
Writes ~/esp-data-dev/perch2/soundscape_pseudo/<out>/{audio.npy -> symlink, probs.npy, meta.json}
  probs.npy (N, 2, K) float16: sigmoid probability of each kept class on each 5 s half (XenoMAE's own window;
  each half is peak-normalised on its own by the published feature extractor).
  Kept classes: XC taxa whose probability reaches KEEP_MIN (default 0.05) somewhere in the pool.
  meta.json "species": kept canonical (GBIF) names, mapped onto a run's label space by name by the collater.
If <src> has truth.npy, the pseudolabel quality is reported exactly as birdcode_soundscape_labels.py does.
Usage: python xenomae_soundscape_labels.py <artifact dir> <src store> <out store>
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

sys.path.insert(0, os.path.expanduser("~/xenomae_src/bioacoustic-ssl"))
from hf_model import XenoMAEFeatureExtractor, XenoMAEForAudioClassification  # noqa: E402

ART = Path(sys.argv[1])
ROOT = Path(os.path.expanduser("~/esp-data-dev/perch2/soundscape_pseudo"))
src, out = ROOT / sys.argv[2], ROOT / sys.argv[3]
KEEP_MIN = float(os.environ.get("KEEP_MIN", "0.05"))
BS = int(os.environ.get("XENOMAE_BS", "64"))
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
out.mkdir(parents=True, exist_ok=True)
audio = np.load(src / "audio.npy", mmap_mode="r")
n = int(os.environ.get("XM_MAX", "0")) or len(audio)
model = XenoMAEForAudioClassification.from_pretrained(ART).eval().to("cuda")
fe = XenoMAEFeatureExtractor.from_pretrained(ART)
names = list(pd.read_parquet(ART / "xc_classes.parquet").sort_values("label_index").canonical_name)
half = np.zeros((n, 2, len(names)), dtype=np.float16)
t0 = time.time()
with torch.no_grad():
    for s in range(0, n, BS // 2):
        w = np.ascontiguousarray(audio[s : min(n, s + BS // 2)]).astype(np.float32) / 32768.0
        halves = torch.from_numpy(w).reshape(-1, 160000)  # (2 * b, 160000): first half, second half, ...
        x = fe(halves, sampling_rate=32000, return_tensors="pt")["input_values"].to("cuda")
        p = torch.sigmoid(model(x).logits.float()).cpu().numpy().reshape(len(w), 2, -1)
        half[s : s + len(w)] = p
        if (s // (BS // 2)) % 50 == 0:
            print(f"{s + len(w)}/{n} windows, {time.time() - t0:.0f}s", flush=True)

np.save(out / "probs_all_classes.npy", half)  # (N, 2, 11737) float16, every output unit (re-thresholdable)
peak = half.reshape(-1, len(names)).max(0)
keep = np.flatnonzero(peak >= KEEP_MIN)
species = [names[c] for c in keep]
probs = np.ascontiguousarray(half[:, :, keep])
np.save(out / "probs.npy", probs)
if not (out / "audio.npy").exists():
    os.symlink(os.path.relpath(os.path.realpath(src / "audio.npy"), out), out / "audio.npy")
flat = probs.reshape(-1, len(species)).astype(np.float32)
print(f"kept {len(species)} of {len(names)} classes (peak >= {KEEP_MIN})")
print("teacher label density: halves with max prob >= 0.5:", float((flat.max(1) >= 0.5).mean()),
      "| >= 0.1:", float((flat.max(1) >= 0.1).mean()), "| mean labels/half at 0.5:", float((flat >= 0.5).sum(1).mean()), flush=True)

report: dict = {}
if (src / "truth.npy").exists() and len(np.load(src / "truth.npy", mmap_mode="r")) == n:
    tr = np.load(src / "truth.npy")
    truth = tr.reshape(-1, tr.shape[-1])
    unknown = np.load(src / "unknown.npy").reshape(-1) if (src / "unknown.npy").exists() else np.zeros(len(truth), bool)
    ref_species = json.load(open(src / "meta.json"))["species"]
    col = {s: i for i, s in enumerate(species)}
    ok = ~unknown
    y = truth[ok].astype(np.float32)
    p = np.zeros_like(y)
    for i, s in enumerate(ref_species):
        if s in col:
            p[:, i] = flat[ok][:, col[s]]
    present = [c for c in range(y.shape[1]) if y[:, c].sum() >= 5]
    ap = {ref_species[c]: float(average_precision_score(y[:, c], p[:, c])) for c in present}
    report = {
        "halves_scored": int(ok.sum()),
        "species_with_5_positives": len(present),
        "annotated_species_missing_from_xenomae_kept": [ref_species[c] for c in present if ref_species[c] not in col],
        "cmAP": float(np.mean(list(ap.values()))) if ap else None,
        "thresholds": {},
    }
    for thr in (0.1, 0.2, 0.3, 0.5, 0.7):
        hit = p >= thr
        tp = float((hit & (y > 0)).sum())
        report["thresholds"][str(thr)] = {"precision": tp / max(1.0, float(hit.sum())), "recall": tp / max(1.0, float(y.sum())),
                                          "labels_per_half": float(hit.sum(1).mean())}
    report["per_species_AP"] = dict(sorted(ap.items(), key=lambda kv: kv[1]))
    print("PSEUDOLABEL QUALITY", json.dumps({k: v for k, v in report.items() if k != "per_species_AP"}, indent=1))
json.dump({"species": species, "teachers": [f"XenoMAE xc-classifier ({ART})"], "source_store": str(src), "n_windows": n,
           "keep_min": KEEP_MIN, "quality": report}, open(out / "meta.json", "w"), indent=1)
print("wrote", out)
