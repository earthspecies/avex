# ruff: noqa: E501
"""BirdCODE (EarthSpeciesProject/sed-birdcode) scores for the PAM pipeline, in the format of pam_pipeline.py infer.

Runs in the sound-event-detection env (jobs/perch2/pam_birdcode.sh). Same windows as the XenoMAE step (5 s, hop HOP=2.5 s,
full windows only) over the same ingested files (ROOT/SRC/download records, LIMIT_HOURS honoured through pam_pipeline);
per window the max frame probability per class (BirdCODE's detection score, as scripts/perch2/birdcode_eval_scores.py)
>= KEEP is stored sparsely in ROOT/SRC/scores_bc/scores_NNNN.npz; species.json = BirdCODE's GBIF canonical names, so
`MODEL_TAG=bc pam_pipeline.py build SRC 0.40` gives BirdCODE events / stats / stores on the same footing.
Usage: python pam_birdcode_infer.py SRC K W
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
os.environ.setdefault("SCORES", "scores_bc")
import pam_pipeline as pp  # noqa: E402
import polars as pl  # noqa: E402
from sound_event_detection.models import FrameDetector  # noqa: E402

src, worker, workers = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
BS = int(os.environ.get("BC_BATCH", "16"))
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
m = pp._work(src)
out_dir = pp.src_dir(src) / "scores_bc"
out_dir.mkdir(parents=True, exist_ok=True)
todo = []
for s in range(worker, pp.NSHARDS, workers):
    rec = pp._records(src, s)
    if rec is None:
        continue
    okk = set(rec.filter(pl.col("ok"))["key"].to_list())
    rows = m.filter((pl.col("shard") == s) & pl.col("key").is_in(list(okk)))
    f = out_dir / f"scores_{s:04d}.npz"
    if len(rows) and not (f.exists() and set(np.load(f)["keys"].tolist()) == set(rows["key"].to_list())):
        todo.append((s, rows))
print(f"birdcode {src} worker {worker}/{workers}: {len(todo)} shards", flush=True)
model = FrameDetector.from_hf_hub("EarthSpeciesProject/sed-birdcode").eval().to("cuda")
assert model.sample_rate == pp.SR and abs(model.window_duration - pp.WIN_S) < 1e-6
json.dump([str(c) for c in model.labels], open(out_dir / "species.json", "w"))
for s, rows in todo:
    keys, paths = rows["key"].to_list(), rows["gcs_path"].to_list()
    t0 = time.time()
    nwin = np.zeros(len(keys), np.int32)
    dur = np.zeros(len(keys), np.float32)
    ok = np.zeros(len(keys), bool)
    win_l, cls_l, prob_l = [], [], []
    offset = 0
    for i, p in enumerate(paths):
        try:
            a = pp._read_audio(p)
        except Exception as exc:  # noqa: BLE001
            print("read failed", p, repr(exc)[:160], flush=True)
            continue
        if a.size < pp.WIN:
            continue
        n = int((a.size - pp.WIN) // pp.HOP) + 1
        nwin[i], dur[i], ok[i] = n, a.size / pp.SR, True
        view = np.lib.stride_tricks.sliding_window_view(a, pp.WIN)[:: pp.HOP][:n]
        for b in range(0, n, BS):
            x = torch.from_numpy(np.ascontiguousarray(view[b : b + BS])).cuda()
            with torch.no_grad():
                pr = torch.sigmoid(model(x).float()).amax(1)
            idx = (pr >= pp.KEEP).nonzero()
            win_l.append((idx[:, 0] + offset + b).cpu().numpy().astype(np.int64))
            cls_l.append(idx[:, 1].cpu().numpy().astype(np.int16))
            prob_l.append(pr[idx[:, 0], idx[:, 1]].cpu().numpy().astype(np.float16))
        offset += n
    final = out_dir / f"scores_{s:04d}.npz"
    tmp = final.with_suffix(".tmp.npz")
    np.savez(tmp, keys=np.asarray(keys), n_windows=nwin, dur=dur, ok=ok,
             win=np.concatenate(win_l) if win_l else np.zeros(0, np.int64), cls=np.concatenate(cls_l) if cls_l else np.zeros(0, np.int16),
             prob=np.concatenate(prob_l) if prob_l else np.zeros(0, np.float16), hop=pp.HOP_S, win_s=pp.WIN_S, keep=pp.KEEP, ckpt="sed-birdcode")
    os.replace(tmp, final)
    el = time.time() - t0
    print(f"shard {s}: {int(ok.sum())} files, {offset} windows, {el:.0f}s ({offset / max(el, 1e-6):.0f} windows/s)", flush=True)
