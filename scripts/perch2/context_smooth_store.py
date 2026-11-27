# ruff: noqa: DOC201
"""Use neighbouring segments / recording-level context to refine soundscape pseudolabels.

Grid of cheap rules applied to a store's (windows, 2 halves, species) probabilities, scored against
the annotations of the source store (measurement only). Windows of a recording are contiguous
(REC_WINDOWS ten-second windows per recording, default 60 = 10 min), so each recording is a
sequence of 2 * REC_WINDOWS five-second segments.

Rules (p = segment x species matrix of one recording):
  nbr_mean(k, a)   p' = (1 - a) p + a * mean of the +-k neighbours (excluding self)
  nbr_max(k, b)    p' = max(p, b * max of the +-k neighbours)
  rec_pow(w)       p' = p * (recording max of the species) ** w          (down-weights one-off detections)
  rec_gate(t)      p' = p if the species reaches t somewhere else in the recording (another segment), else p * 0.5
  combo            nbr_mean then rec_pow
Usage: python context_smooth_store.py <store> [<out store> <rule spec>]   e.g. "nbr_mean:2:0.5+rec_pow:0.5"
Without an output store it only prints the table.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

ROOT = Path(os.path.expanduser("~/esp-data-dev/perch2/soundscape_pseudo"))
RW = int(os.environ.get("REC_WINDOWS", "60"))
src = ROOT / sys.argv[1]
meta = json.load(open(src / "meta.json"))
species = meta["species"]
truth_store = Path(meta["source_store"]) if "source_store" in meta else src
ref = json.load(open(truth_store / "meta.json"))["species"]
col = {s: i for i, s in enumerate(species)}
probs = np.load(src / "probs.npy").astype(np.float32)
n, _, C = probs.shape
assert n % RW == 0, (n, RW)
seq = probs.reshape(n // RW, RW * 2, C)  # (recordings, segments, species)


def nbr_stats(x: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Mean and max over the +-k neighbours (excluding the segment itself), per recording."""
    T = x.shape[1]
    tot = np.zeros_like(x)
    mx = np.zeros_like(x)
    cnt = np.zeros((1, T, 1), dtype=np.float32)
    for d in range(1, k + 1):
        for sl_to, sl_from in ((slice(d, T), slice(0, T - d)), (slice(0, T - d), slice(d, T))):
            tot[:, sl_to] += x[:, sl_from]
            mx[:, sl_to] = np.maximum(mx[:, sl_to], x[:, sl_from])
            cnt[:, sl_to] += 1
    return tot / np.maximum(cnt, 1), mx


def apply(x: np.ndarray, spec: str) -> np.ndarray:
    for part in spec.split("+"):
        name, *a = part.split(":")
        a = [float(v) for v in a]
        if name == "none":
            continue
        if name == "nbr_mean":
            mean, _ = nbr_stats(x, int(a[0]))
            x = (1 - a[1]) * x + a[1] * mean
        elif name == "nbr_max":
            _, mx = nbr_stats(x, int(a[0]))
            x = np.maximum(x, a[1] * mx)
        elif name == "rec_pow":
            x = x * x.max(1, keepdims=True) ** a[0]
        elif name == "rec_gate":
            top2 = np.partition(x, -2, axis=1)[:, -2:, :]  # two largest per recording and species
            other = np.where(x >= top2[:, 1:2, :], top2[:, 0:1, :], top2[:, 1:2, :])  # best OTHER segment
            x = np.where(other >= a[0], x, 0.5 * x)
        elif name == "support":  # BirdCLEF-2021-style temporal support: weak detections need a neighbour
            _, mx = nbr_stats(x, int(a[0]))
            x = np.where((x >= a[1]) | (mx >= 0.1), x, 0.0)
        elif (
            name == "rescue"
        ):  # a strong neighbour lifts a missed segment: p' = max(p, c * neighbour max) if that max >= t_hi
            _, mx = nbr_stats(x, int(a[0]))
            x = np.where(mx >= a[1], np.maximum(x, a[2] * mx), x)
        elif name == "topk":  # at most k species per segment
            k = int(a[0])
            kth = np.partition(x, -k, axis=2)[:, :, -k][:, :, None]
            x = np.where(x >= kth, x, 0.0)
        elif name == "activity":  # scale by the segment's bird activity (max over species), floor a[0]
            x = x * np.maximum(a[0], x.max(2, keepdims=True))
        else:
            raise ValueError(part)
    return x


have_truth = (truth_store / "truth.npy").exists()
if have_truth:
    truth = np.load(truth_store / "truth.npy").reshape(-1, len(ref))
    ok = ~np.load(truth_store / "unknown.npy").reshape(-1)
    y = truth[ok].astype(np.float32)
    present = [c for c in range(y.shape[1]) if y[:, c].sum() >= 5 and ref[c] in col]
    yk = np.zeros((int(ok.sum()), C), dtype=bool)
    for i, s in enumerate(ref):
        if s in col:
            yk[:, col[s]] = y[:, i] > 0


def score(x: np.ndarray) -> dict:
    a = x.reshape(-1, C)[ok]
    out = {"cmAP": float(np.mean([average_precision_score(y[:, c], a[:, col[ref[c]]]) for c in present]))}
    for thr in (0.1, 0.3, 0.5):
        hit = a >= thr
        out[f"P@{thr}"] = float((hit & yk).sum() / max(1, hit.sum()))
        out[f"R@{thr}"] = float((hit & yk).sum() / max(1, yk.sum()))
    return out


if len(sys.argv) > 3:
    out_dir, spec = ROOT / sys.argv[2], sys.argv[3]
    new = apply(seq.copy(), spec).reshape(n, 2, C)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "probs.npy", new.astype(np.float16))
    if not (out_dir / "audio.npy").exists():
        os.symlink(os.path.relpath(os.path.realpath(src / "audio.npy"), out_dir), out_dir / "audio.npy")
    meta.update({"context_rule": spec, "context_from": str(src), "source_store": str(truth_store)})
    if have_truth:
        meta["context_quality"] = {"before": score(seq), "after": score(new)}
        print("before", meta["context_quality"]["before"], "\nafter ", meta["context_quality"]["after"])
    json.dump(meta, open(out_dir / "meta.json", "w"), indent=1)
    print("wrote", out_dir)
else:
    specs = ["none"]
    specs += [f"nbr_mean:{k}:{a}" for k in (1, 2, 4, 8) for a in (0.3, 0.5, 0.7)]
    specs += [f"nbr_max:{k}:{b}" for k in (1, 2, 4) for b in (0.5, 0.8)]
    specs += [f"rec_pow:{w}" for w in (0.25, 0.5, 1.0)]
    specs += [f"rec_gate:{t}" for t in (0.1, 0.3)]
    specs += [f"nbr_mean:{k}:0.5+rec_pow:{w}" for k in (2, 4) for w in (0.25, 0.5)]
    specs += [f"support:{k}:{t}" for k in (2, 6) for t in (0.3, 0.5)]
    specs += [f"rescue:{k}:{t}:{c}" for k in (1, 2) for t in (0.5,) for c in (0.5, 0.8)]
    specs += ["topk:5", "topk:10", "activity:0.3", "support:6:0.5+rescue:1:0.5:0.5", "nbr_mean:2:0.5+support:6:0.5"]
    if os.environ.get("ONLY_NEW"):
        specs = ["none"] + specs[specs.index("support:2:0.3") :]
    print(f"store {src.name}: {n // RW} recordings x {RW * 2} segments x {C} species")
    for spec in specs:
        r = score(apply(seq.copy(), spec))
        print(f"{spec:28s} " + " ".join(f"{k}={v:.3f}" for k, v in r.items()), flush=True)
