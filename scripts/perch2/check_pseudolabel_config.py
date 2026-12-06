# ruff: noqa: DOC201, E501
"""Sanity check of a pseudolabel data config: build the TRAIN dataset exactly as training does (run config + the
given data config), report the pseudolabel join statistics and the per-row event counts, then draw NB batches
through the real train collater (pseudolabel-guided crops) and report crop/label statistics.

Usage: python check_pseudolabel_config.py <run config yml> <data config yml> [<data config yml> ...]
Env: NB (8 batches), BS (64). Reads audio from GCS (no worker processes: threads only).
"""

from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import polars as pl
import torch
import yaml

from avex.configs import RunConfig
from avex.data import segment_reader
from avex.data.dataset import build_dataloaders

NB, BS = int(os.environ.get("NB", "8")), int(os.environ.get("BS", "64"))

for data_cfg in sys.argv[2:]:
    t0 = time.time()
    raw = yaml.safe_load(open(sys.argv[1]))
    raw["dataset_config"] = data_cfg
    raw["num_workers"] = 0
    raw["model_spec"]["device"] = "cpu"
    ac = raw["model_spec"]["audio_config"].setdefault("extra_config", {})
    ac["train_repeats"] = None
    raw["training_params"]["batch_size"] = BS
    cfg = RunConfig.model_validate(raw)
    torch.manual_seed(0)
    train_dl, _, _ = build_dataloaders(cfg, device="cpu")
    ds = train_dl.dataset.ds
    df = ds._data._df
    df = df.collect() if isinstance(df, pl.LazyFrame) else df
    df = df if isinstance(df, pl.DataFrame) else pl.from_pandas(df)
    n_ev = df["mh_ev_species"].list.len()
    sp = df["mh_species"].to_numpy()
    evs = df["mh_ev_species"].to_list()
    own_rec = sum(1 for s, e in zip(sp, evs, strict=False) if e and s in e)
    rep = {
        "data_config": data_cfg,
        "train_rows": len(df),
        "rows_with_events": int((n_ev > 0).sum()),
        "events_joined": int(n_ev.sum()),
        "rows_with_own_species_event": own_rec,
        "events_per_row_with_events_mean": float(n_ev.filter(n_ev > 0).mean() or 0),
        "pseudo_crop_prob": getattr(train_dl.dataset, "pseudo_crop_prob", None),
        "build_s": round(time.time() - t0),
    }
    print("DATASET", json.dumps(rep), flush=True)
    segment_reader.install()
    n_set, n_lab, n_rows, t1 = [], 0, 0, time.time()
    for i, b in enumerate(train_dl):
        if i >= NB:
            break
        s = b.get("mh_species_set")
        s = torch.as_tensor(s) if s is not None else None
        if s is not None:
            k = (s >= 0).sum(1).numpy()
            n_set.extend(k.tolist())
        n_lab += int((torch.as_tensor(b["mh_species"]) >= 0).sum())
        n_rows += len(b["mh_species"])
    k = np.array(n_set) if n_set else np.zeros(1)
    crop = {
        "batches": min(NB, i + 1) if n_rows else 0,
        "crops": n_rows,
        "crops_with_species_label": n_lab,
        "species_per_crop_mean": float(k.mean()),
        "species_per_crop_hist": np.bincount(k.astype(int)).tolist(),
        "s": round(time.time() - t1),
    }
    print("CROPS", json.dumps(crop), flush=True)
