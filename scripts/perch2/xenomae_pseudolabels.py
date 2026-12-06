# ruff: noqa: DOC201, E501
"""Pseudolabel the Xeno-Canto + iNaturalist TRAINING recordings with a XenoMAE multi-head checkpoint, in exactly the
BirdCODE pseudolabel parquet format (scripts/perch2/build_birdcode_pseudolabels.py), plus a BirdCODE+XenoMAE merge.

Steps (all resumable):
  manifest  (avex env, CPU)  xeno-canto `train_unseen` + inaturalist `train_unseen` (alp-data 0.2.0, the splits of
            data_perch2_multihead_pseudo_unseen.yml: BEANS-Zero unseen taxa and validation/test recordings are never
            labelled), rows with a 32 kHz file, BEANS-Zero denylist applied again. -> manifest.parquet
            (key ``xc:<xc_id>`` / ``inat:<originals_path stem>``, path, species, source, lat, lon, background).
  infer K W (avex env, GPU)  worker K of W processes shards K, K+W, ... (NSHARDS shards of the manifest, rows
            i % NSHARDS == shard). Each recording (whole file, at most MAX_SEC s) is cut into 5 s windows (XenoMAE's
            input) with hop HOP (2.5 s); the species head (token-level lme head -> per-window species logit) is run
            on every window; window/class pairs with sigmoid >= KEEP (0.10) are stored sparsely:
            shards/scores_NNNN.npz (rows, n_windows, dur, ok, win, cls, prob). Existing shards are skipped.
  build THR (sound-event-detection env: geopandas + alp-data GBIFConverter; CPU)
            events per recording and class = runs of consecutive windows with prob >= THR; each window owns the
            central HOP seconds of its span (the first/last window extend to the recording edges), so events have
            HOP resolution; event score = max window prob. Geo filter = BirdCODE's LSI rule
            (sound-event-detection lsi_postprocess_cli.filter_by_geography): range-map names -> GBIF canonical; a
            species is dropped from a recording only if it has a range map and no polygon contains the recording
            location (fails open: no coordinates or no map -> kept). Maps: RANGE_MAPS (iNaturalist geomodel 2.35,
            all *.gpkg). Writes
              xenomae_thrTTT/{xc,inat}_NNNN.parquet          (key, begin, end, species, score), BirdCODE schema
              merged_bc040_xm_thrTTT/{xc,inat}_NNNN.parquet  BirdCODE thr040 + XenoMAE: every BirdCODE event is kept
                                                             unchanged (call-level boxes); a XenoMAE event is added
                                                             when it overlaps no BirdCODE event of the same species
                                                             (species or detections BirdCODE missed). Keys only
                                                             BirdCODE has are kept as they are; {src}_x#### parts
                                                             hold recordings only XenoMAE labelled.
              stats_thrTTT.json  counts + weak-label agreement (own species / recordist background) for both models.
            NOTE scores of the two models are on different scales: use pseudolabel_min_score: 0.0 with these files
            (thresholds are applied here; BirdCODE's events are all >= 0.40 already).

Usage: python xenomae_pseudolabels.py manifest | infer K W | build THR
Env: OUT (~/esp-data-dev/perch2/xenomae_pseudolabels), CKPT, NSHARDS (300), HOP (2.5), KEEP (0.10), MAX_SEC (1800),
     THREADS (48), BATCH (512), RANGE_MAPS, BIRDCODE (birdcode_thr040 dir).
"""

from __future__ import annotations

import glob
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import polars as pl

OUT = Path(os.path.expanduser(os.environ.get("OUT", "~/esp-data-dev/perch2/xenomae_pseudolabels")))
CKPT = os.environ.get("CKPT", "runs/perch2/multihead_recipe_xmae/2026-11-28_04-26-57/final_model.pt")
NSHARDS = int(os.environ.get("NSHARDS", "300"))
SR, WIN_S = 32000, 5.0
WIN = int(SR * WIN_S)
HOP_S = float(os.environ.get("HOP", "2.5"))
HOP = int(SR * HOP_S)
KEEP = float(os.environ.get("KEEP", "0.10"))
MAX_SEC = float(os.environ.get("MAX_SEC", "1800"))
THREADS = int(os.environ.get("THREADS", "48"))
BATCH = int(os.environ.get("BATCH", "128"))  # lme head logits are (B, 256 tokens, 14748) floats
RANGE_MAPS = os.path.expanduser(os.environ.get("RANGE_MAPS", "~/nps_noise_study/geography/range_maps_2.35"))
BIRDCODE = os.path.expanduser(os.environ.get("BIRDCODE", "~/esp-data-dev/perch2/birdcode_pseudolabels/birdcode_thr040"))
DENYLIST = "configs/data_configs/perch2/species_sets/beans_zero_unseen_291.json"
SCHEMA = {
    "key": pl.Utf8,
    "begin": pl.List(pl.Float32),
    "end": pl.List(pl.Float32),
    "species": pl.List(pl.Utf8),
    "score": pl.List(pl.Float32),
}


# --------------------------------------------------------------------------------------------- manifest
def manifest() -> None:
    from alp_data.dataset import DatasetConfig, dataset_from_config

    deny = json.load(open(DENYLIST))
    deny = set(deny["species"] if isinstance(deny, dict) else deny)
    parts = []
    for name, src in (("xeno-canto", "xc"), ("inaturalist", "inat")):
        ds, _ = dataset_from_config(DatasetConfig(dataset_name=name, split="train_unseen", version="0.2.0", sample_rate=SR))
        df = ds._data._df
        df = df.collect() if isinstance(df, pl.LazyFrame) else df
        df = df if isinstance(df, pl.DataFrame) else pl.from_pandas(df)
        print(name, df.shape, [c for c in df.columns if c in ("xc_id", "originals_path", "latitudeDecimal", "longitudeDecimal", "background_species_gbif")], flush=True)
        if src == "xc":
            key = pl.lit("xc:") + pl.col("xc_id").cast(pl.Int64).cast(pl.Utf8)
        else:
            stem = pl.col("originals_path").cast(pl.Utf8).str.replace(r"^audio/", "").str.replace(r"\.[A-Za-z0-9]+$", "")
            key = pl.lit("inat:") + stem
        num = lambda c: pl.col(c).cast(pl.Float64, strict=False) if c in df.columns else pl.lit(None, dtype=pl.Float64)  # noqa: E731
        bg = pl.col("background_species_gbif").cast(pl.Utf8) if "background_species_gbif" in df.columns else pl.lit(None, dtype=pl.Utf8)
        # 32khz_path is absolute (gs://) when alp-data resolved it per row, else relative to the dataset's 32 kHz root
        root = str(getattr(ds, "_data_root_32k", None) or ds.data_root).rstrip("/") + "/"
        p32 = pl.col("32khz_path").cast(pl.Utf8)
        print(name, "relative 32 kHz root:", root, flush=True)
        d = df.select(
            key.alias("key"),
            pl.when(p32.str.starts_with("gs://")).then(p32).otherwise(pl.lit(root) + p32).alias("path"),
            pl.col("canonical_name").cast(pl.Utf8).alias("species"),
            pl.lit(src).alias("source"),
            num("latitudeDecimal").alias("lat"),
            num("longitudeDecimal").alias("lon"),
            bg.alias("background"),
        )
        n0 = len(d)
        d = d.filter(pl.col("path").is_not_null() & (pl.col("path") != "") & pl.col("key").is_not_null())
        d = d.filter(~pl.col("species").is_in(list(deny)) | pl.col("species").is_null())
        d = d.unique("key", keep="first", maintain_order=True)
        print(f"{name}: {n0} rows -> {len(d)} with a 32 kHz file and a key (denylist applied, duplicate keys dropped)", flush=True)
        parts.append(d)
    m = pl.concat(parts)
    OUT.mkdir(parents=True, exist_ok=True)
    m.write_parquet(OUT / "manifest.parquet")
    print("manifest", len(m), m.group_by("source").len().to_dicts(), "with coords", int(m["lat"].is_not_null().sum()), flush=True)


# --------------------------------------------------------------------------------------------- infer
def load_model():  # noqa: ANN201
    import torch
    import yaml

    import avex.data.dataset  # noqa: F401  (registers the custom data transforms the run config uses)
    from avex.configs import RunConfig
    from avex.models.get_model import get_model

    run_dir = Path(CKPT).parent
    raw = yaml.safe_load(open(run_dir / "config.yml"))
    raw["model_spec"]["device"] = "cuda"
    mh = raw["model_spec"].setdefault("extra_config", {}).setdefault("multihead", {})
    mh.update(compile_backbone=False, num_sources=0, source_head=False)  # the 1.5M-way recording-ID head is not needed
    cfg = RunConfig.model_validate(raw)
    names = json.load(open(run_dir / "multihead_label_maps.json"))["species"]
    model = get_model(cfg.model_spec, num_classes=len(names))
    state = torch.load(CKPT, map_location="cpu", weights_only=False, mmap=True)
    state = {k.removeprefix("module."): v for k, v in state.get("model_state_dict", state).items()}
    own = model.state_dict()
    res = model.load_state_dict({k: v for k, v in state.items() if k in own and own[k].shape == v.shape}, strict=False)
    bad = [k for k in res.missing_keys if k.startswith(("encoder.", "heads.species"))]
    assert not bad, f"weights missing: {bad[:5]}"
    print(f"model {CKPT}: missing (expected: source head) {res.missing_keys[:4]}", flush=True)
    return model.to("cuda").eval(), names


def read_rec(path: str) -> np.ndarray | None:
    from avex.data import segment_reader

    a, sr = segment_reader.lean_read_gcs(path)
    a = np.asarray(a, dtype=np.float32)
    if a.ndim == 2:
        a = a.mean(1)
    if sr != SR:
        import torch
        import torchaudio.functional as AF

        a = AF.resample(torch.from_numpy(a), sr, SR).numpy()
    return a[: int(MAX_SEC * SR)]


def infer(worker: int, workers: int) -> None:
    import torch
    from concurrent.futures import ThreadPoolExecutor

    torch.backends.cuda.matmul.allow_tf32 = True
    m = pl.read_parquet(OUT / "manifest.parquet", columns=["path"])
    paths = m["path"].to_list()
    (OUT / "shards").mkdir(parents=True, exist_ok=True)
    # Dynamic shard claiming (any number of workers, on any GPUs): worker K starts at its own offset, walks every
    # shard and takes one that has no output and no fresh claim file (claims older than CLAIM_MIN minutes are stale,
    # e.g. from a cancelled job). Static modulo assignment is kept for the first pass order only.
    order = list(range(worker, NSHARDS, workers)) + [s for s in range(NSHARDS) if s % workers != worker]
    todo = [s for s in order if not (OUT / "shards" / f"scores_{s:04d}.npz").exists()]
    print(f"worker {worker}/{workers}: {len(todo)} shards to do; {len(paths)} recordings in the manifest", flush=True)
    if not todo:
        return
    model, names = load_model()
    pool = ThreadPoolExecutor(THREADS)
    claim_min = float(os.environ.get("CLAIM_MIN", "40"))
    for shard in todo:
        if (OUT / "shards" / f"scores_{shard:04d}.npz").exists():
            continue
        claim = OUT / "shards" / f"claim_{shard:04d}"
        if not int(os.environ.get("MAX_ROWS", "0")):
            try:
                fd = os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, f"{os.environ.get('SLURM_JOB_ID')} {worker}".encode())
                os.close(fd)
            except FileExistsError:
                if time.time() - claim.stat().st_mtime < claim_min * 60:
                    continue
                claim.touch()
        t0 = time.time()
        rows = np.arange(shard, len(paths), NSHARDS)
        smoke = int(os.environ.get("MAX_ROWS", "0"))
        if smoke:  # smoke test: a few recordings, written as scores_smoke_NNNN.npz (ignored by build)
            rows = rows[:smoke]
        nwin = np.zeros(len(rows), np.int32)
        dur = np.zeros(len(rows), np.float32)
        ok = np.zeros(len(rows), bool)
        win_l, cls_l, prob_l = [], [], []
        buf, buf_n = [], 0  # pending windows (arrays) and their count
        offset = 0  # global window index within the shard of the next window to enqueue
        flushed = 0

        def flush() -> None:
            nonlocal buf, buf_n, flushed
            if not buf_n:
                return
            x = torch.from_numpy(np.concatenate(buf)).cuda(non_blocking=True)
            for s in range(0, len(x), BATCH):
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    p = torch.sigmoid(model(x[s : s + BATCH])["species"].float())
                idx = (p >= KEEP).nonzero()
                win_l.append((idx[:, 0] + flushed + s).cpu().numpy().astype(np.int64))
                cls_l.append(idx[:, 1].cpu().numpy().astype(np.int16))
                prob_l.append(p[idx[:, 0], idx[:, 1]].cpu().numpy().astype(np.float16))
            flushed += buf_n
            buf, buf_n = [], 0

        def safe_read(i: int):  # noqa: ANN202
            try:
                return read_rec(paths[int(rows[i])])
            except Exception as exc:  # noqa: BLE001
                return exc

        n_fail = 0
        for i, a in enumerate(_bounded_map(pool, safe_read, len(rows), THREADS * 4)):
            if isinstance(a, Exception) or a is None or a.size < SR // 4:
                n_fail += 1
                if n_fail <= 5:
                    print("read failed", paths[int(rows[i])], repr(a)[:160], flush=True)
                continue
            n = max(1, int(np.ceil((a.size - WIN) / HOP)) + 1) if a.size > WIN else 1
            need = (n - 1) * HOP + WIN
            nwin[i], dur[i], ok[i] = n, a.size / SR, True
            if a.size < need:
                a = np.pad(a, (0, need - a.size))
            w = np.lib.stride_tricks.sliding_window_view(a, WIN)[::HOP][:n]
            buf.append(np.ascontiguousarray(w))
            buf_n += n
            offset += n
            if buf_n >= 16 * BATCH:
                flush()
        flush()
        assert flushed == offset == int(nwin.sum())
        final = OUT / "shards" / (f"scores_smoke_{shard:04d}.npz" if smoke else f"scores_{shard:04d}.npz")
        tmp = final.with_suffix(".tmp.npz")
        np.savez(
            tmp, rows=rows.astype(np.int64), n_windows=nwin, dur=dur, ok=ok,
            win=np.concatenate(win_l) if win_l else np.zeros(0, np.int64),
            cls=np.concatenate(cls_l) if cls_l else np.zeros(0, np.int16),
            prob=np.concatenate(prob_l) if prob_l else np.zeros(0, np.float16),
            hop=HOP_S, win_s=WIN_S, keep=KEEP,
        )
        os.replace(tmp, final)
        claim.unlink(missing_ok=True)
        print(
            f"shard {shard}: {len(rows)} recordings ({n_fail} unreadable), {offset} windows, "
            f"{sum(len(c) for c in cls_l)} kept scores, {time.time() - t0:.0f}s ({offset / (time.time() - t0):.0f} windows/s)",
            flush=True,
        )
        if smoke:
            break
    if not (OUT / "species.json").exists():
        json.dump(names, open(OUT / "species.json", "w"))


def _bounded_map(pool, fn, n: int, inflight: int):  # noqa: ANN001, ANN202
    """pool.map in order with at most ``inflight`` pending reads (keeps memory bounded)."""
    from collections import deque

    q: deque = deque()
    nxt = 0
    while nxt < n or q:
        while nxt < n and len(q) < inflight:
            q.append(pool.submit(fn, nxt))
            nxt += 1
        yield q.popleft().result()


# --------------------------------------------------------------------------------------------- build
def _bg_names(text: str | None) -> set[str]:
    if not text:
        return set()
    text = text.split(":", 1)[1] if text.lower().startswith("has background") and ":" in text else text
    return {t.strip().strip("[]'\" ") for t in re.split(r"[|;,]", text)} - {""}


def _events(win_idx: np.ndarray, probs: np.ndarray, n: int, dur: float, thr: float) -> list[tuple[float, float, float]]:
    """Runs of consecutive windows (sorted indices, prob >= thr) -> (begin, end, max prob), HOP-resolution tiles."""
    sel = probs >= thr
    w, p = win_idx[sel], probs[sel]
    out = []
    if not len(w):
        return out
    half = (WIN_S - HOP_S) / 2
    start = prev = int(w[0])
    best = float(p[0])
    for k in range(1, len(w) + 1):
        if k < len(w) and int(w[k]) == prev + 1:
            prev, best = int(w[k]), max(best, float(p[k]))
            continue
        b = 0.0 if start == 0 else start * HOP_S + half
        e = dur if prev == n - 1 else prev * HOP_S + half + HOP_S
        out.append((b, max(b + 0.01, min(e, dur)), best))
        if k < len(w):
            start = prev = int(w[k])
            best = float(p[k])
    return out


def _geo_allowed(pairs: pl.DataFrame) -> np.ndarray:
    """pairs: (lat, lon, species) -> bool keep mask, BirdCODE's fail-open range rule."""
    import geopandas as gpd
    import shapely
    from alp_data.discover import GBIFConverter

    need = set(pairs["species"].unique().to_list())
    conv = GBIFConverter()
    geoms: dict[str, list] = {}
    for f in sorted(glob.glob(f"{RANGE_MAPS}/*.gpkg")):
        g = gpd.read_file(f)
        g = g.to_crs("EPSG:4326") if g.crs is not None and str(g.crs) != "EPSG:4326" else g
        n_used = 0
        for name, geom in zip(g["name"], g.geometry, strict=False):
            try:
                info, ok = conv(name)
            except Exception:  # noqa: BLE001
                ok = False
            gb = info["canonicalName"] if ok else None
            if gb in need and geom is not None:
                geoms.setdefault(gb, []).append(shapely.make_valid(geom))
                n_used += 1
        print(f"range maps {os.path.basename(f)}: {len(g)} rows, {n_used} for detected species", flush=True)
        del g
    keep = np.ones(len(pairs), dtype=bool)
    lat, lon = pairs["lat"].to_numpy(), pairs["lon"].to_numpy()
    sp = pairs["species"].to_numpy()
    has = ~(np.isnan(lat) | np.isnan(lon))
    order = np.argsort(sp, kind="stable")
    bounds = np.flatnonzero(np.r_[True, sp[order][1:] != sp[order][:-1], True])
    for a, b in zip(bounds[:-1], bounds[1:], strict=False):
        rows = order[a:b]
        s = sp[rows[0]]
        if s not in geoms:
            continue
        rows = rows[has[rows]]
        if not len(rows):
            continue
        u = shapely.union_all(geoms[s])
        shapely.prepare(u)
        keep[rows] = shapely.contains_xy(u, lon[rows], lat[rows])
    print(f"geo filter: {len(geoms)} of {len(need)} detected species have range maps; "
          f"{int((~keep).sum())} of {len(pairs)} recording-species pairs removed", flush=True)
    return keep


def _merge_intervals(ev: list[tuple[float, float, str, float]]) -> list[tuple[float, float, str, float]]:
    by: dict[str, list] = {}
    for b, e, s, sc in ev:
        by.setdefault(s, []).append([b, e, sc])
    out = []
    for s, lst in by.items():
        lst.sort()
        cur = lst[0]
        for b, e, sc in lst[1:]:
            if b <= cur[1]:
                cur[1], cur[2] = max(cur[1], e), max(cur[2], sc)
            else:
                out.append((cur[0], cur[1], s, cur[2]))
                cur = [b, e, sc]
        out.append((cur[0], cur[1], s, cur[2]))
    out.sort()
    return out


def _add_new_events(base: list[tuple], extra: list[tuple]) -> list[tuple]:
    """``base`` (BirdCODE) unchanged plus every ``extra`` (XenoMAE) event overlapping no base event of its species."""
    by: dict[str, list] = {}
    for b, e, s, _ in base:
        by.setdefault(s, []).append((b, e))
    out = list(base)
    for b, e, s, sc in extra:
        if not any(b < e2 and b2 < e for b2, e2 in by.get(s, ())):
            out.append((b, e, s, sc))
    out.sort()
    return out


def _write(rows: dict[str, list[tuple]], folder: Path, part_rows: int = 25000) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for old in glob.glob(f"{folder}/*.parquet"):
        os.remove(old)
    for src in ("xc", "inat"):
        keys = sorted(k for k in rows if k.startswith(src + ":"))
        for p, s in enumerate(range(0, len(keys), part_rows)):
            ks = keys[s : s + part_rows]
            d = {
                "key": ks,
                "begin": [[e[0] for e in rows[k]] for k in ks],
                "end": [[e[1] for e in rows[k]] for k in ks],
                "species": [[e[2] for e in rows[k]] for k in ks],
                "score": [[e[3] for e in rows[k]] for k in ks],
            }
            pl.DataFrame(d, schema=SCHEMA).write_parquet(folder / f"{src}_{p:04d}.parquet", compression="zstd")


def build(thr: float) -> None:
    tag = f"thr{int(round(thr * 100)):03d}"
    names = json.load(open(OUT / "species.json"))
    if isinstance(names, dict):  # the label map {name: index}
        inv = [""] * len(names)
        for k, v in names.items():
            inv[int(v)] = k
        names = inv
    m = pl.read_parquet(OUT / "manifest.parquet")
    keys, spec, srcs = m["key"].to_list(), m["species"].to_list(), m["source"].to_list()
    lat = m["lat"].fill_null(np.nan).to_numpy()
    lon = m["lon"].fill_null(np.nan).to_numpy()
    bgs = m["background"].to_list()
    shards = sorted(f for f in glob.glob(str(OUT / "shards" / "scores_[0-9]*.npz")))
    print(f"build {tag}: {len(shards)}/{NSHARDS} shards, {len(m)} manifest rows", flush=True)
    ev_rows: dict[int, list[tuple[float, float, str, float]]] = {}
    st = Counter()
    for f in shards:
        z = np.load(f)
        rows, nwin, dur, ok = z["rows"], z["n_windows"], z["dur"], z["ok"]
        win, cls, prob = z["win"], z["cls"], z["prob"].astype(np.float32)
        sel = prob >= thr
        win, cls, prob = win[sel], cls[sel], prob[sel]
        starts = np.r_[0, np.cumsum(nwin)[:-1]]
        rec = np.searchsorted(starts, win, side="right") - 1
        local = win - starts[rec]
        st["recordings_scored"] += int(ok.sum())
        st["recordings_unreadable"] += int((~ok).sum())
        st["windows"] += int(nwin.sum())
        st["hours_scored"] += float(dur[ok].sum()) / 3600
        order = np.lexsort((local, cls, rec))
        rec, cls, local, prob = rec[order], cls[order], local[order], prob[order]
        b = np.flatnonzero(np.r_[True, (rec[1:] != rec[:-1]) | (cls[1:] != cls[:-1]), True])
        for a, e in zip(b[:-1], b[1:], strict=False):
            r = int(rec[a])
            evs = _events(local[a:e], prob[a:e], int(nwin[r]), float(dur[r]), thr)
            row = int(rows[r])
            ev_rows.setdefault(row, []).extend((x0, x1, names[int(cls[a])], sc) for x0, x1, sc in evs)
    # geo filter on (recording, species) pairs
    pr = [(r, s) for r, evs in ev_rows.items() for s in {e[2] for e in evs}]
    pairs = pl.DataFrame({"row": [p[0] for p in pr], "species": [p[1] for p in pr]})
    pairs = pairs.with_columns(pl.Series("lat", lat[pairs["row"].to_numpy()]), pl.Series("lon", lon[pairs["row"].to_numpy()]))
    keep = _geo_allowed(pairs) if os.environ.get("GEO", "1") == "1" else np.ones(len(pairs), bool)
    drop = {(int(r), s) for r, s, k in zip(pairs["row"].to_list(), pairs["species"].to_list(), keep, strict=False) if not k}
    xm: dict[str, list] = {}
    for r, evs in ev_rows.items():
        kept = sorted(e for e in evs if (r, e[2]) not in drop)
        if kept:
            xm[keys[r]] = kept
    st["events_before_geo"] = sum(len(v) for v in ev_rows.values())
    st["events"] = sum(len(v) for v in xm.values())
    st["recordings_with_events"] = len(xm)
    for s in ("xc", "inat"):
        st[f"{s}_recordings_with_events"] = sum(1 for k in xm if k.startswith(s + ":"))
        st[f"{s}_events"] = sum(len(v) for k, v in xm.items() if k.startswith(s + ":"))
    st["distinct_species"] = len({e[2] for v in xm.values() for e in v})
    _write(xm, OUT / f"xenomae_{tag}")
    print("xenomae written", dict(st), flush=True)

    # BirdCODE (released thr 0.40, geo-filtered) and the merge
    # Merge streamed per BirdCODE part file (BirdCODE's 24.7M events are never all held as Python objects):
    # each BirdCODE part -> merged part of the same name; keys only XenoMAE has -> extra parts {src}_x####.
    key_row = {k: i for i, k in enumerate(keys)}
    agg = {lab: Counter() for lab in ("birdcode", "xenomae", "merged")}

    def agree(k: str, evs: list, label: str) -> None:
        """Recording-level agreement with the weak labels, per detected (recording, species) pair."""
        r = key_row.get(k)
        if r is None:  # not a training recording of the manifest (e.g. BirdCODE events on validation recordings)
            return
        a = agg[label]
        names_bg, o = _bg_names(bgs[r]), spec[r]
        sp = {e[2] for e in evs}
        a["rec"] += 1
        a["events"] += len(evs)
        a["pairs"] += len(sp)
        a["own"] += int(o in sp)
        if names_bg:  # recordist listed background species (~3% of XC rows, none on iNat)
            a["bg_rec"] += 1
            a["bg_rec_pairs"] += len(sp - {o})
            a["bg_hits"] += len((sp - {o}) & names_bg)
            a["bg_listed"] += len(names_bg)

    mdir = OUT / f"merged_bc040_xm_{tag}"
    mdir.mkdir(parents=True, exist_ok=True)
    for old in glob.glob(f"{mdir}/*.parquet"):
        os.remove(old)
    used = set()
    for f in sorted(glob.glob(f"{BIRDCODE}/*.parquet")):
        part: dict[str, list] = {}
        for k, b, e, s, sc in pl.read_parquet(f).iter_rows():
            evs = list(zip(b, e, s, sc, strict=False))
            st["birdcode_recordings"] += 1
            st["birdcode_events"] += len(evs)
            agree(k, evs, "birdcode")
            if k in xm:  # BirdCODE events stay as they are; XenoMAE adds events that overlap no BirdCODE event
                used.add(k)  # of the same species (new species, or new detections of a species)
                evs = _add_new_events(evs, xm[k])
            part[k] = evs
            agree(k, evs, "merged")
        d = {"key": list(part), "begin": [[x[0] for x in v] for v in part.values()], "end": [[x[1] for x in v] for v in part.values()],
             "species": [[x[2] for x in v] for v in part.values()], "score": [[x[3] for x in v] for v in part.values()]}
        pl.DataFrame(d, schema=SCHEMA).write_parquet(mdir / os.path.basename(f), compression="zstd")
        st["merged_recordings"] += len(part)
        st["merged_events"] += sum(len(v) for v in part.values())
    extra = {k: v for k, v in xm.items() if k not in used}
    for k, v in extra.items():
        agree(k, v, "merged")
    for k, v in xm.items():
        agree(k, v, "xenomae")
    tmpd = OUT / f".extra_{tag}"
    _write(extra, tmpd)
    for f in glob.glob(f"{tmpd}/*.parquet"):
        src, num = os.path.basename(f).split("_")
        os.replace(f, mdir / f"{src}_x{num}")
    os.rmdir(tmpd)
    st["merged_recordings"] += len(extra)
    st["merged_events"] += sum(len(v) for v in extra.values())
    st["merged_keys_only_xenomae"] = len(extra)
    for lab, a in agg.items():
        st[f"{lab}_train_recordings_with_events"] = a["rec"]
        st[f"{lab}_train_events"] = a["events"]
        st[f"{lab}_species_pairs"] = a["pairs"]
        st[f"{lab}_species_per_recording"] = a["pairs"] / max(1, a["rec"])
        st[f"{lab}_recordings_with_own_species_frac"] = a["own"] / max(1, a["rec"])
        st[f"{lab}_pairs_own_species_frac"] = a["own"] / max(1, a["pairs"])
        st[f"{lab}_bglisted_recs"] = a["bg_rec"]
        st[f"{lab}_bglisted_other_pairs_in_bg_list_frac"] = a["bg_hits"] / max(1, a["bg_rec_pairs"])
        st[f"{lab}_bglisted_bg_species_recall"] = a["bg_hits"] / max(1, a["bg_listed"])
    st["threshold"] = thr
    st["hop_s"] = HOP_S
    st["checkpoint"] = CKPT
    json.dump(dict(st), open(OUT / f"stats_{tag}.json", "w"), indent=1)
    print("STATS", json.dumps(dict(st), indent=1), flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "manifest":
        manifest()
    elif cmd == "infer":
        infer(int(sys.argv[2]), int(sys.argv[3]))
    elif cmd == "build":
        for t in sys.argv[2:]:
            build(float(t))
    else:
        raise SystemExit(__doc__)
