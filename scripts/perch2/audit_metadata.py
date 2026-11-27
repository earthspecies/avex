"""Audit metadata columns for the Perch-2.0-style multi-head run (no audio is read).

Prints per dataset: row count, columns, fill rates and top values of the columns that feed
the call-type / life-stage heads and the source-prediction ids.
"""

from __future__ import annotations

import sys

import polars as pl
from alp_data.dataset import DatasetConfig, dataset_from_config

SPECS = [
    {"dataset_name": "xeno-canto", "split": "train", "version": "0.2.0", "sample_rate": 32000},
    {"dataset_name": "inaturalist", "split": "train", "version": "0.2.0", "sample_rate": 32000},
    {"dataset_name": "animal-sound-archive", "split": "train", "sample_rate": 32000},
    {"dataset_name": "audioset", "split": "train", "version": "0.2.0", "sample_rate": 32000},
]
VALUE_COLS = ["behavior", "lifeStage", "sex", "soundType", "class", "kingdom"]
ID_COLS = [
    "xc_id",
    "identifier",
    "tsa_id",
    "gbifID",
    "occurrenceID",
    "32khz_path",
    "local_path",
    "canonical_name",
    "labels",
]

for spec in SPECS:
    print("=" * 100)
    print(spec)
    try:
        ds, _ = dataset_from_config(DatasetConfig(**spec))
        df = ds._data._df
        if isinstance(df, pl.LazyFrame):
            df = df.collect()
        if not isinstance(df, pl.DataFrame):
            df = pl.from_pandas(df)
    except Exception as exc:  # noqa: BLE001
        print("FAILED:", repr(exc))
        continue
    n = len(df)
    print("rows:", n)
    print("columns:", df.columns)
    for c in ID_COLS + VALUE_COLS:
        if c not in df.columns:
            continue
        s = df[c]
        print(f"  {c}: dtype={s.dtype} filled={1 - s.null_count() / n:.3f} n_unique={s.n_unique()}")
    for c in VALUE_COLS:
        if c not in df.columns:
            continue
        vc = df[c].cast(pl.Utf8).value_counts(sort=True).head(60)
        print(f"--- top values of {c}")
        for row in vc.iter_rows():
            print(f"    {row[1]:>9}  {row[0]!r}")
    if "labels" in df.columns:
        print("labels sample:", df["labels"].head(3).to_list())
    sys.stdout.flush()
