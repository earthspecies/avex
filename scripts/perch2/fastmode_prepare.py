# ruff: noqa: E501
"""Prepare the fast-feedback environment: the species of BirdSet POW (Powdermill).

Writes ``configs/data_configs/perch2/fastmode_pow_species.json`` with the POW species as
canonical names (the label space of the fast-mode runs) and the eBird-code -> canonical-name
map used to score POW. Also reports how many training / validation recordings each source has
for those species, and the effect of the 500-per-species cap.
"""

from __future__ import annotations

import json
from collections import Counter

import polars as pl
from alp_data.dataset import DatasetConfig, dataset_from_config

import avex.data.observation_org_dataset  # noqa: F401
from avex.data.ebird_taxonomy import load as load_ebird

OUT = "configs/data_configs/perch2/fastmode_pow_species.json"
CAP = 500


def frame(spec: dict) -> pl.DataFrame:
    ds, _ = dataset_from_config(DatasetConfig(**spec))
    df = ds._data._df
    if isinstance(df, pl.LazyFrame):
        df = df.collect()
    return df if isinstance(df, pl.DataFrame) else pl.from_pandas(df)


pow_df = frame({"dataset_name": "birdset", "split": "POW-test_5s", "sample_rate": 32000})
print("POW-test_5s rows:", len(pow_df), "| columns:", pow_df.columns)


def lists(col: str) -> list[list[str]]:
    return [
        json.loads(v) if isinstance(v, str) and v else (list(v) if v is not None else []) for v in pow_df[col].to_list()
    ]


codes = lists("ebird_code_multilabel")
code_counts = Counter(c for row in codes for c in row)
print("segments with >=1 label:", sum(bool(r) for r in codes), "| distinct eBird codes:", len(code_counts))

# eBird code -> scientific name from the eBird v2021 taxonomy (the BirdSet label space), then
# to our GBIF canonical names. `canonical_name_multispecies` in the POW table is NOT parallel
# to `ebird_code_multilabel` (using it mapped 48 codes onto 17 names), so it is not used.
GBIF_SYNONYMS = {
    "Corthylio calendula": "Regulus calendula",  # Ruby-crowned Kinglet
    "Dryobates villosus": "Leuconotopicus villosus",  # Hairy Woodpecker
}
tax = load_ebird("v2021")
code_to_name: dict[str, str] = {}
for c in code_counts:
    sci = tax[c]["sci_name"]
    code_to_name[c] = GBIF_SYNONYMS.get(sci, sci)
missing = []
species = sorted(set(code_to_name.values()))
print("POW species (canonical):", len(species))

SOURCES = {
    "xeno-canto": ({"dataset_name": "xeno-canto", "version": "0.2.0", "sample_rate": 32000}, "train", "validation"),
    "inaturalist": ({"dataset_name": "inaturalist", "version": "0.2.0", "sample_rate": 32000}, "train", "val"),
    "animal-sound-archive": ({"dataset_name": "animal-sound-archive", "sample_rate": 32000}, "train", "validation"),
    "observation_org": ({"dataset_name": "observation_org", "sample_rate": 32000}, "train", "val"),
}
train_counts: Counter = Counter()
val_counts: Counter = Counter()
for name, (spec, tr, va) in SOURCES.items():
    for split, acc in ((tr, train_counts), (va, val_counts)):
        df = frame({**spec, "split": split}).filter(pl.col("canonical_name").is_in(species))
        c = Counter(df["canonical_name"].to_list())
        acc.update(c)
        print(f"{name:22s} {split:11s}: {len(df):7d} recordings of {len(c)} POW species")

capped = {s: min(CAP, train_counts.get(s, 0)) for s in species}
print(f"\nTRAIN: {sum(train_counts.values())} recordings before cap; {sum(capped.values())} after cap {CAP}")
print(
    f"VAL  : {sum(val_counts.values())} recordings; species with val data: {sum(1 for s in species if val_counts.get(s))}/{len(species)}"
)
name_to_code = {n: c for c, n in code_to_name.items()}
print("\nspecies | POW segments | train (capped) | val")
for s in sorted(species, key=lambda x: -train_counts.get(x, 0)):
    print(
        f"   {s:32s} {code_counts[name_to_code[s]]:6d} {train_counts.get(s, 0):7d} ({capped[s]:3d}) {val_counts.get(s, 0):6d}"
    )
no_train = [s for s in species if not train_counts.get(s)]
if no_train:
    print("WARNING: these POW species have no training recordings under that name (synonym?):", no_train)
print("species with NO training data:", no_train)

with open(OUT, "w") as fh:
    json.dump(
        {
            "species": species,
            "ebird_to_canonical": code_to_name,
            "pow_segments_per_code": dict(code_counts),
            "cap": CAP,
        },
        fh,
        indent=1,
    )
print("wrote", OUT)
