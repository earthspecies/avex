# ruff: noqa: E501
"""Training-recording counts of the fast benchmark's 100 reserved species, and their overlap with BirdSet test species."""

import glob
import json
import os
from collections import Counter

import polars as pl
from alp_data.dataset import DatasetConfig, dataset_from_config

from avex.data.ebird_taxonomy import load as load_ebird

res = json.load(open("configs/data_configs/perch2/fastmode_heldout_species.json"))["species"]
tot = Counter()
for name in ("xeno-canto", "inaturalist"):
    ds, _ = dataset_from_config(DatasetConfig(dataset_name=name, split="train", version="0.2.0", sample_rate=32000))
    df = ds._data._df
    df = df.collect() if isinstance(df, pl.LazyFrame) else (df if isinstance(df, pl.DataFrame) else pl.from_pandas(df))
    c = Counter(df["canonical_name"].to_list())
    for s in res:
        tot[s] += c.get(s, 0)
    print(name, "rows of the reserved species:", sum(c.get(s, 0) for s in res), "of", len(df))
vals = sorted(tot.values())
print(
    "reserved species:",
    len(res),
    "| training recordings total",
    sum(vals),
    "| min/median/max",
    vals[0],
    vals[len(vals) // 2],
    vals[-1],
)
print(
    "by size:",
    dict(Counter("<50" if n < 50 else "50-199" if n < 200 else "200-999" if n < 1000 else "1000+" for n in vals)),
)
print("largest:", tot.most_common(15))
t21, t25 = load_ebird("v2021"), load_ebird("v2025")
cache = os.path.expanduser("~/esp-data-dev/perch2/eval_cache")
for fp in sorted(glob.glob(f"{cache}/birdset_*_test5s_max40000_32000_160000.json")):
    codes = {c for labs in json.load(open(fp)) if labs for c in labs}
    names = {t[c]["sci_name"] for c in codes for t in (t21, t25) if c in t}
    print(
        os.path.basename(fp).split("_")[1].upper(),
        "reserved species that are BirdSet test species:",
        sorted(names & set(res)),
    )
