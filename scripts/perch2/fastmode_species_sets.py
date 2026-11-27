# ruff: noqa: E501
"""Build species sets for scaling experiments and audit xeno-canto background-species labels.

Writes (under configs/data_configs/perch2/):
  fastmode_heldout_species.json   the 100 unseen bird species used by the evaluation (reserved:
                                  never part of any training species set)
  species_sets/<name>.json        allowlists: pow12, pow24, pow48 (= POW), and pow48 + the most
                                  frequent other birds: birds96, birds192, birds384, birds768, birds1536
Prints per-set training-recording counts (so fixed-budget breadth/depth grids can be planned)
and an audit of the xeno-canto `Associated Taxa` (recordist-listed background species) column.

CPU only; reads metadata tables, no audio.
"""

from __future__ import annotations

import json
import os
import random
from collections import Counter

import polars as pl
from alp_data.dataset import DatasetConfig, dataset_from_config

import avex.data.observation_org_dataset  # noqa: F401

CFG = "configs/data_configs/perch2"
HELDOUT_SPECIES, HELDOUT_PER_SPECIES = 100, 10  # must match scripts/perch2/eval_fastmode.py


def frame(spec: dict) -> pl.DataFrame:
    ds, _ = dataset_from_config(DatasetConfig(**spec))
    df = ds._data._df
    if isinstance(df, pl.LazyFrame):
        df = df.collect()
    return df if isinstance(df, pl.DataFrame) else pl.from_pandas(df)


pow_file = json.load(open(f"{CFG}/fastmode_pow_species.json"))
pow_species = list(pow_file["species"])
code_counts = pow_file["pow_segments_per_code"]
name_of = pow_file["ebird_to_canonical"]
pow_by_freq = sorted(pow_species, key=lambda s: -sum(c for code, c in code_counts.items() if name_of[code] == s))

SOURCES = {
    "xeno-canto": ({"dataset_name": "xeno-canto", "version": "0.2.0", "sample_rate": 32000}, "train", "validation"),
    "inaturalist": ({"dataset_name": "inaturalist", "version": "0.2.0", "sample_rate": 32000}, "train", "val"),
    "animal-sound-archive": ({"dataset_name": "animal-sound-archive", "sample_rate": 32000}, "train", "validation"),
    "observation_org": ({"dataset_name": "observation_org", "sample_rate": 32000}, "train", "val"),
}
train_counts: Counter = Counter()
val_counts: Counter = Counter()
frames = {}
for name, (spec, tr, va) in SOURCES.items():
    for split, acc in ((tr, train_counts), (va, None)):
        df = frame({**spec, "split": split})
        frames[(name, split)] = df
        birds = df.filter(pl.col("class") == "Aves") if "class" in df.columns else df
        if "32khz_path" in birds.columns:
            birds = birds.filter(pl.col("32khz_path").is_not_null() & (pl.col("32khz_path") != ""))
        c = Counter(birds["canonical_name"].drop_nulls().to_list())
        if acc is not None:
            acc.update(c)
        elif name in ("xeno-canto", "inaturalist"):
            val_counts.update(c)
        print(f"{name:22s} {split:11s}: {len(birds):8d} bird recordings, {len(c):6d} species")

# ---- reserved held-out species: same rule as the evaluation script (species outside POW, >=10 val clips)
eligible = sorted(sp for sp, n in val_counts.items() if n >= HELDOUT_PER_SPECIES and sp not in set(pow_species))
heldout = sorted(random.Random(0).sample(eligible, min(HELDOUT_SPECIES, len(eligible))))
json.dump(
    {"species": heldout, "per_species": HELDOUT_PER_SPECIES},
    open(f"{CFG}/fastmode_heldout_species.json", "w"),
    indent=1,
)
print(f"\nheld-out species: {len(heldout)} chosen from {len(eligible)} eligible (reserved from all training sets)")

# ---- nested species sets
os.makedirs(f"{CFG}/species_sets", exist_ok=True)
reserved = set(heldout)
others = [sp for sp, _ in train_counts.most_common() if sp not in set(pow_species) and sp not in reserved]
sets = {"pow12": pow_by_freq[:12], "pow24": pow_by_freq[:24], "pow48": pow_species}
for n in (96, 192, 384, 768, 1536):
    sets[f"birds{n}"] = pow_species + others[: n - len(pow_species)]
print(
    "\nset | species | train recordings available | with cap 500 | cap 128 | cap 64 | cap 32 | cap 16 | min per species"
)
for name, species in sets.items():
    json.dump({"species": sorted(species)}, open(f"{CFG}/species_sets/{name}.json", "w"), indent=1)
    counts = [train_counts.get(s, 0) for s in species]
    caps = [sum(min(c, cap) for c in counts) for cap in (500, 128, 64, 32, 16)]
    print(
        f"{name:10s} | {len(species):5d} | {sum(counts):8d} | "
        + " | ".join(f"{c:7d}" for c in caps)
        + f" | {min(counts)}"
    )

# ---- xeno-canto background species audit
xc = frames[("xeno-canto", "train")]
col = next(
    (c for c in xc.columns if c.lower().replace("_", " ") in ("associated taxa", "associatedtaxa", "also")), None
)
print(
    "\nxeno-canto background-species column:",
    col,
    "| columns containing 'taxa'/'also':",
    [c for c in xc.columns if "taxa" in c.lower() or "also" in c.lower() or "background" in c.lower()],
)
if col:
    sub = xc.filter(pl.col("canonical_name").is_in(pow_species))
    vals = sub[col].to_list()
    filled = [v for v in vals if v not in (None, "", "[]")]
    print(
        f"POW-species xeno-canto train recordings: {len(vals)}; with a background list: {len(filled)} ({len(filled) / max(1, len(vals)):.1%})"
    )
    print("examples:", [str(v)[:160] for v in filled[:6]])
    all_species = set(train_counts)
    n_items, matched, in_pow = 0, 0, 0
    per_rec = []
    for v in filled:
        text = str(v).strip("[]")
        items = [t.strip().strip("'\"") for t in text.replace(";", ",").replace("|", ",").split(",") if t.strip()]
        per_rec.append(len(items))
        for it in items:
            n_items += 1
            matched += it in all_species
            in_pow += it in set(pow_species)
    if per_rec:
        per_rec.sort()
        print(
            f"background entries: {n_items}; mean per listed recording {n_items / len(per_rec):.2f}, median {per_rec[len(per_rec) // 2]}, max {per_rec[-1]}"
        )
        print(
            f"entries matching a canonical species name exactly: {matched} ({matched / max(1, n_items):.1%}); of which POW species: {in_pow}"
        )
    whole = xc[col].to_list()
    print(
        f"all xeno-canto train recordings with a background list: {sum(v not in (None, '', '[]') for v in whole)} of {len(whole)}"
    )
print("done")
