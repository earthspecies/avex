# ruff: noqa: E501
"""Report the size / class balance of AudioSet train under several per-class caps."""

import json

import polars as pl
from alp_data.dataset import DatasetConfig, dataset_from_config

from avex.data.cap_per_class import select_capped

ds, _ = dataset_from_config(DatasetConfig(dataset_name="audioset", split="train", version="0.2.0", sample_rate=32000))
df = ds._data._df
if isinstance(df, pl.LazyFrame):
    df = df.collect()
labels = [json.loads(s) if s else [] for s in df["labels"].to_list()]
print("rows", len(labels))
for cap in (100, 200, 300, 500, 1000, 2000):
    mask, kept = select_capped(labels, cap)
    c = sorted(kept.values())
    top = sorted(kept.items(), key=lambda kv: -kv[1])[:4]
    print(
        f"cap={cap:5d} rows={sum(mask):7d} classes={len(c)} min={c[0]} p10={c[len(c) // 10]} median={c[len(c) // 2]} max={c[-1]} top={top}"
    )
