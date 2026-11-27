# ruff: noqa: E501
"""Audit the unified species label space of the multi-head corpus.

Checks that xeno-canto, iNaturalist, animal-sound-archive and observation.org link to ONE
species ontology through ``canonical_name`` (no duplicated classes for the same taxon):

1. per-source species counts, pairwise overlaps and the size of the union;
2. the same GBIF taxon key mapped to different canonical names (within / across sources);
3. the same canonical name carrying different taxon keys or different genus/family/class;
4. name-shape problems: case/whitespace variants, non-binomials (genus-only, trinomials,
   hybrids, "sp."), and names that collide after normalisation;
5. cross-source near-duplicates: different canonical names with the same normalised binomial.
"""

from __future__ import annotations

import re
from collections import defaultdict
from itertools import combinations

import polars as pl
from alp_data.dataset import DatasetConfig, dataset_from_config

import avex.data.observation_org_dataset  # noqa: F401

SPECS = {
    "xeno-canto": {"dataset_name": "xeno-canto", "split": "train", "version": "0.2.0", "sample_rate": 32000},
    "inaturalist": {"dataset_name": "inaturalist", "split": "train", "version": "0.2.0", "sample_rate": 32000},
    "animal-sound-archive": {"dataset_name": "animal-sound-archive", "split": "train", "sample_rate": 32000},
    "observation_org": {"dataset_name": "observation_org", "split": "train", "sample_rate": 32000},
}
KEYS = ["gbifID", "speciesKey", "taxonKey"]
TAXO = ["genus", "family", "order", "class"]
EXTRA = ["scientific_name_unified", "species", "species_scientific", "lifeStage", "32khz_path"]


def norm(name: str) -> str:
    """Lower-cased first two tokens with punctuation/authority stripped.

    Returns
    -------
    str
        Normalised binomial.
    """
    toks = re.sub(r"[^a-zA-Z\- ]", " ", name).lower().split()
    return " ".join(toks[:2])


frames = {}
for src, spec in SPECS.items():
    print("=" * 100)
    print(src, spec)
    try:
        ds, _ = dataset_from_config(DatasetConfig(**spec))
        df = ds._data._df
        if isinstance(df, pl.LazyFrame):
            df = df.collect()
        if not isinstance(df, pl.DataFrame):
            df = pl.from_pandas(df)
    except Exception as exc:  # noqa: BLE001
        print("FAILED TO LOAD:", repr(exc))
        continue
    keep = [c for c in ["canonical_name"] + KEYS + TAXO + EXTRA if c in df.columns]
    print("rows:", len(df), "| columns kept:", keep)
    for c in keep:
        print(f"   {c}: filled={1 - df[c].null_count() / len(df):.3f} n_unique={df[c].n_unique()}")
    if "lifeStage" in df.columns:
        print("   lifeStage values:", df["lifeStage"].value_counts(sort=True).head(8).rows())
    frames[src] = df.select(keep).with_columns(pl.lit(src).alias("src"))

species = {s: set(f["canonical_name"].drop_nulls().unique().to_list()) for s, f in frames.items()}
print("\n" + "=" * 100 + "\n1. SPECIES COUNTS AND OVERLAPS")
for s, v in species.items():
    print(f"   {s}: {len(v)} species")
union = set().union(*species.values())
print(f"   UNION: {len(union)}   (sum of per-source counts: {sum(len(v) for v in species.values())})")
for a, b in combinations(species, 2):
    inter = species[a] & species[b]
    print(
        f"   {a} & {b}: {len(inter)} shared | only {a}: {len(species[a] - species[b])} | only {b}: {len(species[b] - species[a])}"
    )

allrows = pl.concat(
    [f.select(["canonical_name", "src"] + [c for c in KEYS + TAXO if c in f.columns]) for f in frames.values()],
    how="diagonal_relaxed",
)
allrows = allrows.filter(pl.col("canonical_name").is_not_null())

print("\n2. SAME TAXON KEY -> DIFFERENT canonical_name (would split one taxon over several classes)")
for key in KEYS:
    if key not in allrows.columns:
        continue
    g = (
        allrows.filter(pl.col(key).is_not_null())
        .group_by(key)
        .agg(
            pl.col("canonical_name").unique().alias("names"), pl.col("src").unique().alias("srcs"), pl.len().alias("n")
        )
        .filter(pl.col("names").list.len() > 1)
        .sort("n", descending=True)
    )
    print(f"   by {key}: {len(g)} keys with >1 canonical_name, covering {int(g['n'].sum()) if len(g) else 0} rows")
    for row in g.head(15).iter_rows(named=True):
        print(f"      {row[key]}  n={row['n']}  srcs={row['srcs']}  names={row['names'][:6]}")

print("\n3. SAME canonical_name -> DIFFERENT key / taxonomy (would merge different taxa into one class)")
for col in KEYS + TAXO:
    if col not in allrows.columns:
        continue
    g = (
        allrows.filter(pl.col(col).is_not_null())
        .group_by("canonical_name")
        .agg(
            pl.col(col).cast(pl.Utf8).unique().alias("vals"), pl.col("src").unique().alias("srcs"), pl.len().alias("n")
        )
        .filter(pl.col("vals").list.len() > 1)
        .sort("n", descending=True)
    )
    print(f"   by {col}: {len(g)} names with >1 value, covering {int(g['n'].sum()) if len(g) else 0} rows")
    for row in g.head(8).iter_rows(named=True):
        print(f"      {row['canonical_name']!r}  n={row['n']}  srcs={row['srcs']}  {col}={row['vals'][:6]}")

print("\n4. NAME SHAPE")
counts = dict(allrows.group_by("canonical_name").agg(pl.len()).iter_rows())
shape = defaultdict(list)
for name in union:
    n_tok = len(name.split())
    if name != name.strip() or "  " in name:
        shape["whitespace"].append(name)
    if n_tok == 1:
        shape["one token (genus or higher rank)"].append(name)
    elif n_tok >= 3:
        shape["three+ tokens (subspecies / authority / hybrid)"].append(name)
    if re.search(r"\bsp\.?$|\bspp\.?$| x |×|\?|/|\(", name):
        shape["sp./hybrid/uncertain marker"].append(name)
    if n_tok >= 2 and not (name.split()[0][0].isupper() and name.split()[1].islower()):
        shape["unusual capitalisation"].append(name)
for k, names in shape.items():
    rows = sum(counts.get(n, 0) for n in names)
    names = sorted(names, key=lambda n: -counts.get(n, 0))
    print(f"   {k}: {len(names)} classes, {rows} rows; e.g. {[(n, counts.get(n, 0)) for n in names[:10]]}")

print("\n5. DIFFERENT canonical_name, SAME NORMALISED BINOMIAL (likely duplicate classes)")
by_norm = defaultdict(set)
for name in union:
    by_norm[norm(name)].add(name)
dups = {k: v for k, v in by_norm.items() if len(v) > 1}
src_of = defaultdict(set)
for s, v in species.items():
    for name in v:
        src_of[name].add(s)
print(f"   {len(dups)} normalised binomials map to >1 canonical_name ({sum(len(v) for v in dups.values())} classes)")
for k, v in sorted(dups.items(), key=lambda kv: -sum(counts.get(n, 0) for n in kv[1]))[:30]:
    print(f"      {k}: " + " | ".join(f"{n!r} n={counts.get(n, 0)} {sorted(src_of[n])}" for n in sorted(v)))

print("\n6. LOWER-CASE COLLISIONS (exact duplicates up to case/whitespace)")
by_low = defaultdict(set)
for name in union:
    by_low[" ".join(name.lower().split())].add(name)
low = {k: v for k, v in by_low.items() if len(v) > 1}
print(f"   {len(low)} collisions; e.g. {list(low.items())[:10]}")
