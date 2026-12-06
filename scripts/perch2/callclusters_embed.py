# ruff: noqa: DOC201, E501
"""Call-type study, step 1 (GPU job): embed every own-species BirdCODE CALL of a fast-mode cell.

Window-level fine clusters (fineclusters_embed.py) embed 5 s windows, which mix several calls of a
long recording. Here every detected event of the recording's own species is embedded on its own.

Per training recording (rows exactly as in fineclusters_embed.py / every run of the cell):
  * own-species events = BirdCODE events (mh_ev_begin/end/species from the cell's pseudolabel_path,
    score >= the run's pseudolabel_min_score) whose species is the recording's species;
  * one block of at most BLOCK s (60) holding the most own events is read (one range read; a
    whole long recording is not needed for call diversity), and up to MAXEV (16) of the events
    in it are kept, evenly spread in time;
  * the block is cut into consecutive 5 s windows (the training crop length) and run through the
    encoder's backbone; the (C, F, T) feature map is averaged over frequency, the windows'
    time columns are concatenated (~0.31 s per column), and
      span  = mean of the columns that overlap the event [begin, end]   (in-context call
              embedding; the same pooling as the model's ``embedding``, restricted in time)
      crop  = ``embedding`` of a short crop centred on the event, of length
              clip(ceil(duration + 0.5 s), 1, 3) s, taken from the real audio around it
              (isolates the call from neighbouring calls; no zero padding unless the file is
              shorter than the crop)
Encoder: the full-scale 15k-species baseline (FULL_ENCODER, as fineclusters' ``full``).

Output ~/esp-data-dev/perch2/fine_clusters/calls_<cell>/:
  rows.parquet      per training row: row, key, species, calltype ("|"-joined coarse xc tags),
                    n_own_events (all), n_embedded, block_start, read_ok
  events.parquet    per embedded event: row, key, species, begin, end (seconds in the recording)
  emb_span.npy / emb_crop.npy   (E, D) float16, aligned with events.parquet
  info.json         counts and duration statistics

Usage: python scripts/perch2/callclusters_embed.py <cell> [<cell> ...]
Env: BLOCK (60), MAXEV (16), THREADS (48), CHUNK (512 recordings), FULL_ENCODER.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fineclusters_embed as fe  # noqa: E402  (installs the deterministic window placement)

import avex.data.multihead_targets as mht  # noqa: E402
from avex.data import segment_reader  # noqa: E402

BLOCK = float(os.environ.get("BLOCK", "60"))
MAXEV = int(os.environ.get("MAXEV", "16"))
THREADS = int(os.environ.get("THREADS", "48"))
CHUNK = int(os.environ.get("CHUNK", "512"))
PAD = 1.0
SR, WIN = fe.SR, fe.WIN
dev = fe.dev


def plan_row(row: dict) -> tuple[list[tuple[float, float]], int, float, float] | None:
    """Own events to embed, total own events, segment centre and segment length (s)."""
    sp = row.get("mh_species", -1)
    ev = sorted(
        (float(b), float(e))
        for b, e, s in zip(row.get("mh_ev_begin") or [], row.get("mh_ev_end") or [], row.get("mh_ev_species") or [], strict=False)
        if s == sp and e > b
    )
    if not ev:
        return None
    best, bi, bj = -1, 0, 0
    j = 0
    for i in range(len(ev)):  # block starting at event i: events ending before begin_i + BLOCK
        j = max(j, i)
        while j + 1 < len(ev) and ev[j + 1][1] <= ev[i][0] + BLOCK:
            j += 1
        if j - i + 1 > best:
            best, bi, bj = j - i + 1, i, j
    sel = ev[bi : bj + 1]
    if len(sel) > MAXEV:
        idx = np.linspace(0, len(sel) - 1, MAXEV).round().astype(int)
        sel = [sel[k] for k in sorted(set(idx.tolist()))]
    lo = max(0.0, sel[0][0] - PAD)
    hi = max(e for _, e in sel) + PAD
    length = max(hi - lo, 5.0)
    return sel, len(ev), (lo + hi) / 2, length


def backbone(model: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Frequency-averaged feature map (B, C, T) of waveforms (B, N)."""
    spec = model.process_audio(x).contiguous(memory_format=torch.channels_last)
    return model.model.features(spec).float().mean(dim=2)


def main(cell: str, model: torch.nn.Module) -> None:
    t0 = time.time()
    run_dir, ds, df = fe.cell_rows(cell)
    segment_reader.install()
    out = fe.OUT_ROOT / f"calls_{cell}"
    out.mkdir(parents=True, exist_ok=True)
    n = len(df)
    sp_names = df["canonical_name"].cast(pl.Utf8).to_list()
    keys = fe.keys_of(df)
    vocab = mht.CALLTYPE_VOCAB
    calltypes = ["|".join(sorted(vocab[i] for i in (c or []) if 0 <= i < len(vocab))) for c in df["mh_calltype"].to_list()]
    rows = df.select([c for c in ("mh_species", "mh_ev_begin", "mh_ev_end", "mh_ev_species") if c in df.columns]).to_dicts()
    plans = [plan_row(r) for r in rows]
    del rows
    n_ev = [0 if p is None else p[1] for p in plans]
    print(
        f"cell {cell}: {n} rows, {sum(p is not None for p in plans)} with own events, "
        f"{sum(len(p[0]) for p in plans if p)} events to embed of {sum(n_ev)} ({time.time() - t0:.0f}s)",
        flush=True,
    )
    block_start = np.full(n, -1.0)
    read_ok = np.zeros(n, dtype=bool)
    ev_rows, ev_b, ev_e, span_parts, crop_parts = [], [], [], [], []

    def read(i: int) -> np.ndarray | None:
        p = plans[i]
        if p is None:
            return None
        try:
            segment_reader.set_plan(p[3], p[2], "lean_range")
            try:
                a = np.asarray(ds[i]["audio"], dtype=np.float32)
            finally:
                block_start[i] = segment_reader.pop_start()
            if a.ndim == 2:
                a = a.mean(0) if a.shape[0] < a.shape[1] else a.mean(1)
            if a.size < SR // 2:
                return None
            read_ok[i] = True
            return a
        except Exception as exc:  # noqa: BLE001
            if i < 50 or i % 5000 == 0:
                print("read failed", i, repr(exc)[:160], flush=True)
            return None

    durs = []
    with ThreadPoolExecutor(THREADS) as pool:
        for s in range(0, n, CHUNK):
            idx = list(range(s, min(n, s + CHUNK)))
            auds = list(pool.map(read, idx))
            # ---- span: tile each block into 5 s windows ----
            wins, owner = [], []
            for i, a in zip(idx, auds, strict=True):
                if a is None:
                    continue
                nw = max(1, math.ceil(a.size / WIN))
                pad = np.zeros(nw * WIN, dtype=np.float32)
                pad[: a.size] = a
                wins.append(pad.reshape(nw, WIN))
                owner += [i] * nw
            if not wins:
                continue
            flat = torch.from_numpy(np.concatenate(wins))
            fmaps = []
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                for b in range(0, flat.size(0), 256):
                    fmaps.append(backbone(model, flat[b : b + 256].to(dev)).cpu())
            fmap = torch.cat(fmaps)  # (W, C, T)
            n_t = fmap.size(-1)
            dt = (WIN / SR) / n_t
            owner = np.asarray(owner)
            crops: dict[int, list[tuple[int, np.ndarray]]] = {1: [], 2: [], 3: []}
            for i, a in zip(idx, auds, strict=True):
                if a is None:
                    continue
                w = torch.from_numpy(np.flatnonzero(owner == i))
                cols = fmap[w].permute(1, 0, 2).reshape(fmap.size(1), -1)  # (C, nw*T)
                starts = np.arange(cols.size(1)) * dt
                for b, e in plans[i][0]:
                    rb, re_ = b - block_start[i], e - block_start[i]
                    m = (starts < re_) & (starts + dt > rb)
                    if not m.any():
                        m[min(int(max(rb, 0) / dt), cols.size(1) - 1)] = True
                    k = len(ev_rows)
                    ev_rows.append(i)
                    ev_b.append(b)
                    ev_e.append(e)
                    durs.append(e - b)
                    span_parts.append(cols[:, torch.from_numpy(m)].mean(1).numpy().astype(np.float16))
                    L = int(min(3, max(1, math.ceil(e - b + 0.5))))
                    want = L * SR
                    c = int((rb + re_) / 2 * SR)
                    lo = max(0, min(c - want // 2, a.size - want))
                    seg = np.zeros(want, dtype=np.float32)
                    piece = a[lo : lo + want]
                    seg[: piece.size] = piece
                    crops[L].append((k, seg))
            crop_emb: dict[int, np.ndarray] = {}
            for L, items in crops.items():
                if not items:
                    continue
                x = torch.from_numpy(np.stack([c for _, c in items]))
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    for b in range(0, x.size(0), 512):
                        e_ = backbone(model, x[b : b + 512].to(dev)).mean(-1).cpu().numpy().astype(np.float16)
                        for (k, _), v in zip(items[b : b + 512], e_, strict=True):
                            crop_emb[k] = v
            base = len(crop_parts)
            for k in range(base, len(ev_rows)):
                crop_parts.append(crop_emb[k])
            print(
                f"{cell}: {s + len(idx)}/{n} rows, {len(ev_rows)} events, read ok {read_ok[: s + len(idx)].sum()}, "
                f"{time.time() - t0:.0f}s",
                flush=True,
            )
    E = len(ev_rows)
    np.save(out / "emb_span.npy", np.stack(span_parts) if E else np.zeros((0, 1), np.float16))
    np.save(out / "emb_crop.npy", np.stack(crop_parts) if E else np.zeros((0, 1), np.float16))
    pl.DataFrame(
        {
            "row": ev_rows,
            "key": [keys[i] for i in ev_rows],
            "species": [sp_names[i] for i in ev_rows],
            "begin": ev_b,
            "end": ev_e,
        }
    ).write_parquet(out / "events.parquet")
    n_emb = np.bincount(np.asarray(ev_rows, dtype=np.int64), minlength=n) if E else np.zeros(n, int)
    pl.DataFrame(
        {
            "row": np.arange(n),
            "key": keys,
            "species": sp_names,
            "calltype": calltypes,
            "n_own_events": n_ev,
            "n_embedded": n_emb,
            "block_start": block_start,
            "read_ok": read_ok,
        }
    ).write_parquet(out / "rows.parquet")
    d = np.asarray(durs)
    info = {
        "cell": cell,
        "run": str(run_dir),
        "encoder": fe.FULL,
        "rows": n,
        "rows_with_own_events": int(sum(p is not None for p in plans)),
        "rows_read_ok": int(read_ok.sum()),
        "events_embedded": E,
        "own_events_total": int(sum(n_ev)),
        "events_per_row_with_events_mean": float(n_emb[n_emb > 0].mean()) if E else 0.0,
        "duration_quantiles_s": {str(q): float(np.quantile(d, q)) for q in (0.05, 0.25, 0.5, 0.75, 0.95)} if E else {},
        "block": BLOCK,
        "maxev": MAXEV,
    }
    json.dump(info, open(out / "info.json", "w"), indent=1)
    print("DONE", cell, json.dumps(info), flush=True)


if __name__ == "__main__":
    model = fe.load_encoder(fe.FULL)
    for c in sys.argv[1:]:
        main(c, model)
        torch.cuda.empty_cache()
    print("ALL DONE", flush=True)
