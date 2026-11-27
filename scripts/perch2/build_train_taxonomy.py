# ruff: noqa: E501
"""species -> {genus, family, order, class} for every species in the training sources (metadata only).

Writes configs/data_configs/perch2/train_taxonomy.json, used by the unseen-taxa evaluation to decide, per run,
whether a held-out species' genus / family is present in that run's training label space.
"""

import json

import polars as pl
from alp_data.dataset import DatasetConfig, dataset_from_config
from alp_data.discover import GBIFConverter

conv = GBIFConverter()
out: dict[str, dict] = {}
COLS = ("genus", "family", "order", "class")
for name, split, kw in (
    ("xeno-canto", "train", {"version": "0.2.0"}),
    ("inaturalist", "train", {"version": "0.2.0"}),
    ("animal-sound-archive", "train", {}),
    ("observation_org", "train", {}),
):
    ds, _ = dataset_from_config(DatasetConfig(dataset_name=name, split=split, sample_rate=32000, **kw))
    df = ds._data._df
    df = df.collect() if isinstance(df, pl.LazyFrame) else (df if isinstance(df, pl.DataFrame) else pl.from_pandas(df))
    have = [c for c in COLS if c in df.columns]
    t = df.select(["canonical_name", *have]).unique(subset=["canonical_name"]).drop_nulls("canonical_name")
    new = 0
    for row in t.iter_rows(named=True):
        sp = row["canonical_name"]
        if sp in out and all(out[sp].get(c) for c in COLS):
            continue
        rec = {c: row.get(c) for c in have}
        if not all(rec.get(c) for c in COLS):
            try:
                info, ok = conv(sp)
            except Exception:  # noqa: BLE001
                info, ok = {}, False
            for c in COLS:
                rec[c] = rec.get(c) or (info.get(c) if ok else None)
        rec["genus"] = rec.get("genus") or sp.split()[0]
        out[sp] = {**out.get(sp, {}), **{c: rec.get(c) for c in COLS}}
        new += 1
    print(name, len(df), "rows;", len(t), "species;", new, "added; taxonomy columns present:", have)
print(
    "species:",
    len(out),
    "| without family:",
    sum(1 for v in out.values() if not v.get("family")),
    "| genera:",
    len({v["genus"] for v in out.values()}),
    "| families:",
    len({v["family"] for v in out.values() if v.get("family")}),
)
json.dump(out, open("configs/data_configs/perch2/train_taxonomy.json", "w"))
# denylist for FUTURE full-scale runs: every BEANS-Zero unseen label under either name
lab = json.load(open("configs/data_configs/perch2/beans_zero_unseen_labels.json"))
old = set(json.load(open("configs/data_configs/perch2/species_sets/beans_zero_unseen_291.json"))["species"])
deny = sorted(old | set(lab) | {v["canonical"] for v in lab.values() if v["canonical"]})
json.dump(
    {
        "species": deny,
        "note": "BEANS-Zero unseen-species/-genus/-family labels (both the benchmark's name and the GBIF canonical "
        "name) plus the 291 species missing from the train_unseen splits. Use for full-scale runs from 2026-11-27 on.",
    },
    open("configs/data_configs/perch2/species_sets/beans_zero_unseen_all.json", "w"),
    indent=1,
)
print("denylist v2:", len(deny), "names; of which present in the training sources:", len(set(deny) & set(out)))
