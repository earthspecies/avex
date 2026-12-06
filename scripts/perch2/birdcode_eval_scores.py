# ruff: noqa: E501
"""Score the fast-mode evaluation windows with BirdCODE (EarthSpeciesProject/sed-birdcode), step 1 of 2.

Runs in the sound-event-detection checkout's environment (jobs/perch2/birdcode_eval_endpoints.sh); step 2
(scripts/perch2/birdcode_eval_endpoints.py, avex env) maps BirdCODE's label space onto ours and computes exactly
the metrics of scripts/perch2/eval_fastmode.py.

Input : the cached evaluation windows of eval_fastmode.py, ~/esp-data-dev/perch2/eval_cache/<name>_32000_160000.npy
        ((N, 160000) int16, 5 s at 32 kHz). 5 s is BirdCODE's own window (38 frames at 7.6 frames/s), so each
        window is one forward pass, no padding.
Output: <out dir>/<name>.npz with
          max    (N, C) float16  max frame probability per class (BirdCODE's detection score: an event at threshold
                                 t exists in the window iff max >= t, before geo filter / NMS)
          pooled (N, C) float16  BirdCODE's clip score (tempered pooling of the frame probabilities, as its own
                                 run_as_classifier / BirdSet clip evaluation)
          emb    (N, 1024) float16  mean of the ConvNeXt backbone's last hidden state (embedding metrics)
        <out dir>/classes.json   BirdCODE class names (GBIF canonical scientific names)
A set whose .npz exists is skipped (resumable).

Usage: python birdcode_eval_scores.py <out dir> <cache name> [<cache name> ...]
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sound_event_detection.models import FrameDetector
from sound_event_detection.utils.pooling import tempered_pooling

CACHE = Path(os.path.expanduser(os.environ.get("AVEX_EVAL_CACHE", "~/esp-data-dev/perch2/eval_cache")))
BS = int(os.environ.get("BC_BATCH", "32"))
out_dir = Path(sys.argv[1])
names = sys.argv[2:]
out_dir.mkdir(parents=True, exist_ok=True)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

model = FrameDetector.from_hf_hub("EarthSpeciesProject/sed-birdcode").eval().to("cuda")
print(
    f"BirdCODE loaded: sample rate {model.sample_rate}, window {model.window_duration}s, frame rate {model.frame_rate}, "
    f"{len(model.labels)} classes, pooling temperature {getattr(model, 'pooling_temperature', 1.0)}",
    flush=True,
)
assert model.sample_rate == 32000
json.dump([str(c) for c in model.labels], open(out_dir / "classes.json", "w"))
win = int(model.window_duration * model.sample_rate)
hooked: dict = {}
backbone = getattr(getattr(model, "encoder", None), "backbone", None)
if backbone is not None:
    backbone.register_forward_hook(
        lambda _m, _i, o: hooked.__setitem__("emb", getattr(o, "last_hidden_state", o).float().mean(dim=(2, 3)))
    )

for name in names:
    fp = out_dir / f"{name}.npz"
    if fp.exists():
        print(f"{name}: done already", flush=True)
        continue
    audio = np.load(CACHE / f"{name}_32000_160000.npy", mmap_mode="r")
    n = len(audio)
    t0 = time.time()
    mx = pooled = emb = None
    for s in range(0, n, BS):
        w = np.ascontiguousarray(audio[s : s + BS]).astype(np.float32) / 32767.0
        if w.shape[1] < win:
            w = np.pad(w, ((0, 0), (0, win - w.shape[1])))
        x = torch.from_numpy(w[:, :win]).to("cuda")
        with torch.no_grad():
            p = torch.sigmoid(model(x).float())  # (b, T, C): exactly FrameDetector.run for a single window
            pool = tempered_pooling(p, temperature=float(getattr(model, "pooling_temperature", 1.0)), dim=1)
        if mx is None:
            c = p.shape[-1]
            mx = np.zeros((n, c), dtype=np.float16)
            pooled = np.zeros((n, c), dtype=np.float16)
            print(f"{name}: {n} windows, frames per window {p.shape[1]}, classes {c}", flush=True)
        mx[s : s + len(w)] = p.amax(1).cpu().numpy()
        pooled[s : s + len(w)] = pool.cpu().numpy()
        if "emb" in hooked:
            e = hooked.pop("emb").cpu().numpy()
            if emb is None:
                emb = np.zeros((n, e.shape[1]), dtype=np.float16)
            emb[s : s + len(w)] = e
        if (s // BS) % 50 == 0:
            print(f"  {name} {s + len(w)}/{n} ({time.time() - t0:.0f}s)", flush=True)
    tmp = out_dir / f"{name}.tmp.npz"
    np.savez(tmp, max=mx, pooled=pooled, emb=emb if emb is not None else np.zeros((n, 1), np.float16))
    os.replace(tmp, fp)
    print(f"{name}: {n} windows in {time.time() - t0:.0f}s -> {fp}", flush=True)
print("BIRDCODE SCORES DONE")
