# ruff: noqa: E501
"""What do the `train_unseen` splits hold out? (CPU job; reads only the metadata tables.)

For xeno-canto and iNaturalist (alp-data, ALP_DATA_XC_INAT_VERSION as set by the job): rows and species in
`train` vs `train_unseen`, the removed species with their recording counts and taxonomy, and how the removed set
intersects the species we evaluate on (BirdSet test sets, POW, Dartmouth, the fast benchmark's 100 reserved species).
Also counts rows of the removed species in animal-sound-archive and observation.org (which have no unseen-safe split).
"""

from __future__ import annotations

import glob
import json
import os
from collections import Counter

import polars as pl
from alp_data.dataset import DatasetConfig, dataset_from_config

from avex.data.ebird_taxonomy import load as load_ebird


def frame(name: str, split: str) -> pl.DataFrame:
    ds, _ = dataset_from_config(DatasetConfig(dataset_name=name, split=split, version="0.2.0", sample_rate=32000))
    df = ds._data._df
    df = df.collect() if isinstance(df, pl.LazyFrame) else df
    return df if isinstance(df, pl.DataFrame) else pl.from_pandas(df)


TAX = [
    "kingdom",
    "phylum",
    "class",
    "order",
    "family",
    "genus",
    "taxon_class",
    "class_name",
    "order_name",
    "family_name",
]
removed_all: Counter = Counter()
tax_of: dict[str, dict] = {}
for name, tr, tr_unseen in (("xeno-canto", "train", "train_unseen"), ("inaturalist", "train", "train_unseen")):
    a, b = frame(name, tr), frame(name, tr_unseen)
    cols = [c for c in TAX if c in a.columns]
    print(f"\n=== {name}: columns with taxonomy {cols}")
    ca, cb = Counter(a["canonical_name"].to_list()), Counter(b["canonical_name"].to_list())
    ca.pop(None, None), cb.pop(None, None)
    gone = {s: n for s, n in ca.items() if s not in cb}
    shrunk = {s: (n, cb[s]) for s, n in ca.items() if s in cb and cb[s] < n}
    print(
        f"{name}: train {len(a)} rows / {len(ca)} species; train_unseen {len(b)} rows / {len(cb)} species; "
        f"delta {len(a) - len(b)} rows ({100 * (len(a) - len(b)) / len(a):.2f}%)"
    )
    print(
        f"  species removed entirely: {len(gone)} ({sum(gone.values())} rows); species only reduced: {len(shrunk)} "
        f"({sum(x - y for x, y in shrunk.values())} rows); species only in train_unseen: {len(set(cb) - set(ca))}"
    )
    hist = Counter(
        "1-9" if n < 10 else "10-49" if n < 50 else "50-199" if n < 200 else "200-999" if n < 1000 else "1000+"
        for n in gone.values()
    )
    print("  removed species by number of training recordings:", dict(sorted(hist.items())))
    removed_all.update(gone)
    if cols:
        t = a.select(["canonical_name", *cols]).unique(subset=["canonical_name"])
        for row in t.iter_rows(named=True):
            tax_of.setdefault(row["canonical_name"], {c: row[c] for c in cols})
        for c in cols[:4]:
            cc = Counter(str(tax_of.get(s, {}).get(c)) for s in gone)
            print(f"  removed species by {c}:", cc.most_common(12))
    for split in ("unseen_holdout",):
        try:
            h = frame(name, split)
            ch = Counter(h["canonical_name"].to_list())
            print(
                f"  {split}: {len(h)} rows / {len(ch)} species; of the removed species {len(set(gone) & set(ch))} are in it"
            )
        except Exception as exc:  # noqa: BLE001
            print(f"  {split}: not available ({repr(exc)[:100]})")

removed = set(removed_all)
print(
    f"\n=== union: {len(removed)} species removed from at least one source, {sum(removed_all.values())} training recordings"
)
print("top 60 removed species by training recordings:")
for s, n in removed_all.most_common(60):
    print(f"   {n:6d}  {s}  {tax_of.get(s, {})}")
json.dump(
    {"removed": dict(removed_all.most_common()), "taxonomy": {s: tax_of.get(s, {}) for s in removed}},
    open(os.path.expanduser("~/esp-data-dev/perch2/unseen_split_audit.json"), "w"),
    indent=1,
)

# ---- other training sources
for name, split in (("animal-sound-archive", "train"), ("observation_org", "train")):
    try:
        ds, _ = dataset_from_config(DatasetConfig(dataset_name=name, split=split, sample_rate=32000))
        df = ds._data._df
        df = (
            df.collect()
            if isinstance(df, pl.LazyFrame)
            else (df if isinstance(df, pl.DataFrame) else pl.from_pandas(df))
        )
        c = Counter(df["canonical_name"].to_list())
        hit = {s: n for s, n in c.items() if s in removed}
        print(f"{name}: {len(df)} rows; removed-set species present: {len(hit)} species / {sum(hit.values())} rows")
    except Exception as exc:  # noqa: BLE001
        print(f"{name}: could not check ({repr(exc)[:120]})")

# ---- intersections with what we evaluate on
cfg = "configs/data_configs/perch2"
pow_species = set(json.load(open(f"{cfg}/fastmode_pow_species.json"))["species"])
fast_heldout = set(json.load(open(f"{cfg}/fastmode_heldout_species.json"))["species"])
print(f"\nPOW 48 species in the removed set: {sorted(pow_species & removed)}")
print(f"fast-benchmark reserved 100 species in the removed set: {len(fast_heldout & removed)}")
t21, t25 = load_ebird("v2021"), load_ebird("v2025")
cache = os.path.expanduser("~/esp-data-dev/perch2/eval_cache")
for fp in sorted(glob.glob(f"{cache}/birdset_*_test5s_max40000_32000_160000.json")):
    codes = {c for labs in json.load(open(fp)) if labs for c in labs}
    names = set()
    for c in codes:
        for t in (t21, t25):
            if c in t:
                names.add(t[c]["sci_name"])
    hit = sorted(names & removed)
    print(
        f"{os.path.basename(fp).split('_')[1].upper()}: {len(codes)} species, {len(hit)} in the removed set: {hit[:12]}"
    )
for store in ("dart_holdout_ens8",):
    try:
        m = json.load(open(os.path.expanduser(f"~/esp-data-dev/perch2/soundscape_pseudo/{store}/meta.json")))
        print(
            f"Dartmouth teacher species ({len(m['species'])}) in the removed set: {sorted(set(m['species']) & removed)}"
        )
    except Exception as exc:  # noqa: BLE001
        print("dartmouth check failed", repr(exc)[:80])
