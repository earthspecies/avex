# ruff: noqa: E501
"""Counts and taxon make-up of the BEANS-Zero unseen-species / -genus / -family test splits (metadata only)."""

import json
import os
from collections import Counter

import pandas as pd
from alp_data.dataset import DatasetConfig, dataset_from_config

aud = json.load(open(os.path.expanduser("~/esp-data-dev/perch2/unseen_split_audit.json")))
removed, tax = set(aud["removed"]), aud["taxonomy"]
for level in ("species", "genus", "family"):
    ds, _ = dataset_from_config(
        DatasetConfig(dataset_name="beans_zero", split=f"unseen-{level}-sci", sample_rate=32000)
    )
    df = ds._data
    df = df._df if hasattr(df, "_df") else df
    df = df.to_pandas() if hasattr(df, "to_pandas") else pd.DataFrame(df)
    print(f"\n=== unseen-{level}-sci: {len(df)} rows; columns {list(df.columns)}")
    row = df.iloc[0].to_dict()
    print("first row:", {k: (str(v)[:90]) for k, v in row.items()})
    for col in ("output", "label", "species", "canonical_name", "source_dataset", "dataset_name", "task"):
        if col in df.columns:
            c = Counter(df[col].astype(str))
            vals = sorted(c.values())
            print(
                f"  {col}: {len(c)} distinct; clips per value min/median/max {vals[0]}/{vals[len(vals) // 2]}/{vals[-1]}; "
                f">=5: {sum(v >= 5 for v in vals)}, >=10: {sum(v >= 10 for v in vals)}; top {c.most_common(6)}"
            )
    lab = next((c for c in ("output", "label", "species", "canonical_name") if c in df.columns), None)
    if lab:
        names = set(df[lab].astype(str))
        hit = names & removed
        print(f"  labels that are in the 291 removed species: {len(hit)} of {len(names)}")
        cls = Counter(tax.get(n, {}).get("class", "unknown") for n in names)
        print("  taxonomic class of the labels (via the removed-species table):", dict(cls))
        clips_cls = Counter(tax.get(n, {}).get("class", "unknown") for n in df[lab].astype(str))
        print("  clips per class:", dict(clips_cls))
        not_in = sorted(names - removed)[:15]
        print("  labels NOT in the removed set (first 15):", not_in)
    for col in ("duration", "audio_duration", "length"):
        if col in df.columns:
            print(f"  {col}: median {df[col].median():.1f}s, max {df[col].max():.1f}s")
