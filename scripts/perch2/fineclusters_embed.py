# ruff: noqa: DOC201, E501
"""Fine-cluster study, step 1 (GPU job): embed every TRAINING recording of a fast-mode cell.

For each cell (the name of an existing fast-mode run, whose config defines the training rows:
species allowlist + per-species cap, so the rows are exactly those of every run of that cell),
up to NCROPS 5 s windows per recording are read, centred on the recording's own-species
BirdCODE events (spread over the recording; the middle event is crop 0), or at random positions
when the recording has no own-species event. Each window is embedded (mean-pooled EfficientNet
feature map, the ``embedding`` output) by two encoders:
  tier  the cell's own baseline model (runs/perch2/fast/<cell>/<latest>/final_model.pt)
  full  the full-scale 15k-species baseline (FULL_ENCODER)

Output ~/esp-data-dev/perch2/fine_clusters/emb_<cell>/:
  meta.parquet       key (xc:/inat:/path: as multihead_targets), species, calltype (coarse set,
                     "|"-joined, "" if unknown), n_own_events, crop_centres
  valid.npy          (N, NCROPS) bool
  emb_<tag>.npy      (N, NCROPS, D) float16

Usage: python scripts/perch2/fineclusters_embed.py <cell> [<cell> ...]
Env: NCROPS (3), THREADS (48), FULL_ENCODER, CHUNK (1024 recordings per read/embed chunk).
"""

from __future__ import annotations

import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
import torch
import yaml

import avex.data.multihead_targets as mht
from avex.configs import RunConfig
from avex.data import segment_reader
from avex.data.dataset import build_dataloaders
from avex.models.get_model import get_model

OUT_ROOT = Path(os.path.expanduser("~/esp-data-dev/perch2/fine_clusters"))
FULL = os.environ.get("FULL_ENCODER", "runs/perch2/multihead_phase1_pseudo_bce/2026-11-26_07-36-22/final_model.pt")
NCROPS = int(os.environ.get("NCROPS", "3"))
THREADS = int(os.environ.get("THREADS", "48"))
CHUNK = int(os.environ.get("CHUNK", "1024"))
SR, SEG = 32000, 5.0
WIN = int(SR * SEG)
dev = torch.device("cuda")


def _centred_start(n_frames: int, want: int, sr: int, centre: float | None) -> int:
    """Deterministic window placement: centred on ``centre`` (random only without a centre)."""
    if n_frames <= want:
        return 0
    last = n_frames - want
    if centre is None:
        return random.randint(0, last)
    return int(min(max(int(centre * sr) - want // 2, 0), last))


segment_reader._choose_start = _centred_start  # this process only


def latest(run: Path) -> Path:
    return run if (run / "config.yml").exists() else sorted(p for p in run.iterdir() if (p / "config.yml").exists())[-1]


def load_encoder(ckpt: str) -> torch.nn.Module:
    run_dir = Path(ckpt).parent
    raw = yaml.safe_load(open(run_dir / "config.yml"))
    raw["model_spec"]["device"] = "cuda"
    mh = raw["model_spec"].setdefault("extra_config", {}).setdefault("multihead", {})
    mh["compile_backbone"] = False
    mh["num_sources"] = 0  # the recording-ID head is not needed for embeddings (1.5M rows at full scale)
    mh["source_head"] = False
    cfg = RunConfig.model_validate(raw)
    n_species = len(json.load(open(run_dir / "multihead_label_maps.json"))["species"])
    model = get_model(cfg.model_spec, num_classes=n_species)
    try:
        state = torch.load(ckpt, map_location="cpu", weights_only=False, mmap=True)
    except Exception as exc:  # noqa: BLE001 - legacy (non-zip) checkpoints cannot be memory-mapped
        print("mmap load failed, full load:", repr(exc)[:120], flush=True)
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
    state = state.get("model_state_dict", state)
    own = model.state_dict()
    state = {k.removeprefix("module."): v for k, v in state.items()}
    state = {k: v for k, v in state.items() if k in own and own[k].shape == v.shape}
    res = model.load_state_dict(state, strict=False)
    print(
        f"encoder {ckpt}: loaded {len(state)} tensors, missing {len(res.missing_keys)} {res.missing_keys[:6]}",
        flush=True,
    )
    bad = [k for k in res.missing_keys if k.startswith("model.features")]
    assert not bad, f"backbone weights missing: {bad[:5]}"
    return model.to(dev).eval()


def cell_rows(cell: str):  # noqa: ANN201
    run_dir = latest(Path(f"runs/perch2/fast/{cell}"))
    raw = yaml.safe_load(open(run_dir / "config.yml"))
    raw["model_spec"]["device"] = "cuda"
    raw["model_spec"]["audio_config"].setdefault("extra_config", {})["train_repeats"] = None
    raw["num_workers"] = 0
    cfg = RunConfig.model_validate(raw)
    train_dl, _, _ = build_dataloaders(cfg, device="cuda")
    ads = train_dl.dataset
    ds = ads.ds
    df = ds._data._df
    if isinstance(df, pl.LazyFrame):
        df = df.collect()
    if not isinstance(df, pl.DataFrame):
        df = pl.from_pandas(df)
    return run_dir, ds, df


def keys_of(df: pl.DataFrame) -> list[str | None]:
    exprs = []
    if "xc_id" in df.columns:
        xc = pl.col("xc_id")
        exprs.append(pl.when(xc.is_not_null()).then(pl.lit("xc:") + xc.cast(pl.Int64).cast(pl.Utf8)))
    if "originals_path" in df.columns:
        inat = pl.col("originals_path").cast(pl.Utf8)
        stem = inat.str.replace(r"^audio/", "").str.replace(r"\.[A-Za-z0-9]+$", "")
        exprs.append(pl.when(inat.is_not_null()).then(pl.lit("inat:") + stem))
    p = pl.col("32khz_path").cast(pl.Utf8)
    exprs.append(pl.when(p.is_not_null()).then(pl.lit("path:") + p))
    return df.select(pl.coalesce(exprs).alias("k"))["k"].to_list()


def crop_centres(row: dict) -> tuple[list[float | None], int]:
    begins, ends, sps = row.get("mh_ev_begin") or [], row.get("mh_ev_end") or [], row.get("mh_ev_species") or []
    own = sorted(
        (float(b) + float(e)) / 2 for b, e, s in zip(begins, ends, sps, strict=False) if s == row["mh_species"]
    )
    if not own:
        return [None] * NCROPS, 0
    pick = sorted(set(np.linspace(0, len(own) - 1, min(NCROPS, len(own))).round().astype(int).tolist()))
    centres = [own[i] for i in pick]
    mid = len(centres) // 2
    return [centres[mid]] + centres[:mid] + centres[mid + 1 :], len(own)


def main(cell: str, encoders: dict[str, torch.nn.Module | str]) -> None:
    t0 = time.time()
    run_dir, ds, df = cell_rows(cell)
    segment_reader.install()
    out = OUT_ROOT / f"emb_{cell}"
    out.mkdir(parents=True, exist_ok=True)
    n = len(df)
    sp_names = df["canonical_name"].cast(pl.Utf8).to_list()
    keys = keys_of(df)
    vocab = mht.CALLTYPE_VOCAB
    calltypes = [
        "|".join(sorted(vocab[i] for i in (c or []) if 0 <= i < len(vocab))) for c in df["mh_calltype"].to_list()
    ]
    rows = df.select(
        [c for c in ("mh_species", "mh_ev_begin", "mh_ev_end", "mh_ev_species") if c in df.columns]
    ).to_dicts()
    plans = [crop_centres(r) for r in rows]
    print(
        f"cell {cell}: {n} train rows, {len(set(sp_names))} species, {sum(p[1] > 0 for p in plans)} with own events; "
        f"run {run_dir} ({time.time() - t0:.0f}s)",
        flush=True,
    )
    pl.DataFrame(
        {
            "key": keys,
            "species": sp_names,
            "calltype": calltypes,
            "n_own_events": [p[1] for p in plans],
            "crop_centres": [[-1.0 if c is None else c for c in p[0]] for p in plans],
        }
    ).write_parquet(out / "meta.parquet")

    if "tier" in encoders and isinstance(encoders["tier"], str):
        encoders["tier"] = load_encoder(encoders["tier"])
    valid = np.zeros((n, NCROPS), dtype=bool)
    embs = {}

    def read(i: int) -> np.ndarray:
        wins = np.zeros((NCROPS, WIN), dtype=np.float32)
        for j, c in enumerate(plans[i][0]):
            try:
                segment_reader.set_plan(SEG, c, "lean_range")
                try:
                    a = np.asarray(ds[i]["audio"], dtype=np.float32)
                finally:
                    segment_reader.pop_start()
                if a.ndim == 2:
                    a = a.mean(0) if a.shape[0] < a.shape[1] else a.mean(1)
                a = a[:WIN]
                if a.size < SR // 2:
                    continue
                wins[j, : a.size] = a
                valid[i, j] = True
            except Exception as exc:  # noqa: BLE001
                if i < 50 or i % 5000 == 0:
                    print("read failed", i, repr(exc)[:160], flush=True)
        return wins

    with ThreadPoolExecutor(THREADS) as pool:
        for s in range(0, n, CHUNK):
            idx = list(range(s, min(n, s + CHUNK)))
            wins = np.stack(list(pool.map(read, idx)))  # (c, K, WIN)
            flat = torch.from_numpy(wins.reshape(-1, WIN))
            for tag, model in encoders.items():
                res = []
                with torch.no_grad():
                    for b in range(0, flat.size(0), 256):
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            e = model(flat[b : b + 256].to(dev))["embedding"]
                        res.append(e.float().cpu().numpy())
                e = np.concatenate(res).reshape(len(idx), NCROPS, -1).astype(np.float16)
                if tag not in embs:
                    embs[tag] = np.lib.format.open_memmap(
                        out / f"emb_{tag}.npy", mode="w+", dtype=np.float16, shape=(n, NCROPS, e.shape[-1])
                    )
                embs[tag][s : s + len(idx)] = e
            print(
                f"{cell}: {s + len(idx)}/{n} recordings, valid crops {valid[: s + len(idx)].mean():.3f}, "
                f"{time.time() - t0:.0f}s",
                flush=True,
            )
    for m in embs.values():
        m.flush()
    np.save(out / "valid.npy", valid)
    json.dump(
        {
            "cell": cell,
            "run": str(run_dir),
            "n": n,
            "ncrops": NCROPS,
            "encoders": list(encoders),
            "full_encoder": FULL,
            "valid_frac": float(valid.mean()),
            "rows_any_valid": int(valid.any(1).sum()),
        },
        open(out / "info.json", "w"),
        indent=1,
    )
    print("DONE", cell, out, flush=True)


if __name__ == "__main__":
    full = load_encoder(FULL)
    for cell in sys.argv[1:]:
        tier = str(latest(Path(f"runs/perch2/fast/{cell}")) / "final_model.pt")
        encs = {"tier": tier, "full": full}
        main(cell, encs)
        del encs["tier"]
        torch.cuda.empty_cache()
    print("ALL DONE", flush=True)
