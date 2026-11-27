# ruff: noqa: E501
"""Range-filter a soundscape pseudolabel store with the iNaturalist open range maps (geomodel 2.35).

Same rule as BirdCODE's LSI geo filter (sound-event-detection lsi_postprocess_cli.filter_by_geography)
and ~/nps_noise_study/code/nlm2_inat_rangefilter.py: range-map names -> GBIF canonical names; a
species is removed only if it HAS a range map and no polygon of it contains the site (fails open).
Pool-level mask: a species is zeroed when it is out of range at EVERY site of the store (the
Dartmouth sites are 4 neighbouring parks). Stores that span regions need a per-window site index.

Writes <out>/probs.npy (masked), audio.npy symlink, meta.json (+ "range_filter" block with the
removed species and, when the source store has annotations, label quality before/after).
Usage: python range_mask_store.py <src store> <out store>      (run in the sound-event-detection env)
"""

from __future__ import annotations

import glob
import io
import json
import os
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
from alp_data.discover import GBIFConverter
from alp_data.io import filesystem_from_path
from shapely.geometry import Point
from sklearn.metrics import average_precision_score

ROOT = Path(os.path.expanduser("~/esp-data-dev/perch2/soundscape_pseudo"))
RM = Path(os.path.expanduser(os.environ.get("RANGE_MAPS", "~/nps_noise_study/geography/range_maps_2.35")))
SITES_CSV = os.environ.get("SITES_CSV", "gs://esp-data-ingestion/dartmouth-avian-soundscapes/v0.1.0/all.csv")
src, out = ROOT / sys.argv[1], ROOT / sys.argv[2]
meta = json.load(open(src / "meta.json"))
truth_store = Path(meta["source_store"]) if "source_store" in meta else src  # BirdCODE stores point at the audio store
site_ids = set(json.load(open(truth_store / "meta.json")).get("sites") or [])

with filesystem_from_path(SITES_CSV).open(SITES_CSV, "rb") as fh:
    df = pd.read_csv(io.BytesIO(fh.read()), usecols=["site_id", "latitude", "longitude"]).dropna()
df["site_id"] = df["site_id"].astype(str)
sites = df.groupby("site_id")[["latitude", "longitude"]].mean().reset_index()
if site_ids:
    sites = sites[sites.site_id.isin(site_ids)]
print(
    f"{len(sites)} sites; lat {sites.latitude.min():.2f}..{sites.latitude.max():.2f}, "
    f"lon {sites.longitude.min():.2f}..{sites.longitude.max():.2f}",
    flush=True,
)
# BUFFER_KM: a species counts as in range if its polygon comes within this distance of the site. With 0
# (BirdCODE's rule) the iNaturalist map excluded Common Raven at the Dartmouth sites, where it is annotated.
BUFFER_KM = float(os.environ.get("BUFFER_KM", "0"))
geom = [Point(lo, la) for la, lo in zip(sites.latitude, sites.longitude, strict=False)]
if BUFFER_KM > 0:
    geom = [g.buffer(BUFFER_KM / 111.0) for g in geom]  # degrees; good enough away from the poles
pts = gpd.GeoDataFrame(sites, geometry=geom, crs="EPSG:4326")
print("buffer km:", BUFFER_KM)

conv = GBIFConverter()


def canon(n: str) -> str | None:
    try:
        info, ok = conv(n)
        return info["canonicalName"] if ok else None
    except Exception:  # noqa: BLE001
        return None


species: list[str] = meta["species"]
mapped, inside = set(), set()
for f in sorted(glob.glob(str(RM / "*.gpkg"))):
    if os.environ.get("RANGE_CLASSES", "Aves") not in Path(f).name and os.environ.get("RANGE_CLASSES", "Aves") != "all":
        continue
    allnames = pyogrio.read_dataframe(f, read_geometry=False, columns=["name"])["name"]
    g = gpd.read_file(f, mask=pts.to_crs(pyogrio.read_info(f)["crs"])).to_crs("EPSG:4326")  # polygons touching a site
    g["geometry"] = g.geometry.make_valid()  # invalid polygons silently never match in a spatial join
    for dbg in filter(None, os.environ.get("DEBUG_SPECIES", "Corvus corax").split(",")):
        if (allnames == dbg).any():
            rows = g[g["name"] == dbg]
            full = gpd.read_file(f, where=f"name = '{dbg}'")
            print(
                f"DEBUG {dbg} in {Path(f).name}: rows near sites {len(rows)}; full rows {len(full)}, crs {full.crs}, "
                f"bounds {full.to_crs('EPSG:4326').total_bounds.round(2).tolist() if len(full) else None}, "
                f"valid {full.geometry.is_valid.tolist()[:3]}, geom types {full.geometry.geom_type.tolist()[:3]}, "
                f"contains first site after make_valid: "
                f"{bool(full.to_crs('EPSG:4326').geometry.make_valid().contains(pts.geometry.iloc[0].centroid).any()) if len(full) else None}",
                flush=True,
            )
    hit = gpd.sjoin(pts, g[["name", "geometry"]], predicate="within" if BUFFER_KM == 0 else "intersects")
    mapped |= set(allnames)
    inside |= set(hit["name"])
    print(f"{Path(f).name}: {len(allnames)} maps, {hit['name'].nunique()} species in range at >=1 site", flush=True)
mapped_g = {canon(m) or m for m in mapped}
inside_g = {canon(m) or m for m in inside}
gname = {s: (s if s in mapped_g else (canon(s) or s)) for s in species}
has_map = np.array([gname[s] in mapped_g for s in species])
in_range = np.array([gname[s] in inside_g for s in species])
drop = has_map & ~in_range
print(
    f"store species {len(species)}: {int(has_map.sum())} have a range map, {int(drop.sum())} out of range at every site "
    f"(removed), {int((~has_map).sum())} without a map (kept)"
)

probs = np.load(src / "probs.npy")
flat = probs.reshape(-1, probs.shape[-1]).astype(np.float32)
# Evidence override: the maps have false exclusions (Common Raven at Dartmouth, even with a 150 km buffer).
# A species the teacher detects at >= KEEP_THR in at least KEEP_N segments of the pool is kept.
KEEP_THR, KEEP_N = float(os.environ.get("KEEP_THR", "0.3")), int(os.environ.get("KEEP_N", "0"))
if KEEP_N > 0:
    often = (flat >= KEEP_THR).sum(0) >= KEEP_N
    print(
        f"evidence override (>= {KEEP_THR} in >= {KEEP_N} segments) keeps {int((drop & often).sum())} out-of-range species:",
        [s for s, d, o in zip(species, drop, often, strict=False) if d and o][:40],
    )
    drop = drop & ~often
print(
    "probability mass removed: share of labels >= 0.5 that were out of range:",
    float((flat[:, drop] >= 0.5).sum() / max(1, (flat >= 0.5).sum())),
    "| >= 0.1:",
    float((flat[:, drop] >= 0.1).sum() / max(1, (flat >= 0.1).sum())),
)
top = np.argsort(-(flat[:, drop] >= 0.3).sum(0))[:15]
print(
    "most frequent removed species (halves >= 0.3):",
    [(np.array(species)[drop][i], int((flat[:, drop][:, i] >= 0.3).sum())) for i in top],
)
masked = probs.copy()
masked[:, :, drop] = 0
# COMPACT_MIN: drop classes that never reach this probability after masking (a 15k-class teacher store is
# ~3 GB per data-loader worker otherwise). Only applied when the source store has no annotations to score.
COMPACT_MIN = float(os.environ.get("COMPACT_MIN", "0"))
out.mkdir(parents=True, exist_ok=True)
np.save(out / "probs.npy", masked)
if not (out / "audio.npy").exists():
    os.symlink(os.path.relpath(os.path.realpath(src / "audio.npy"), out), out / "audio.npy")

quality: dict = {}
if (truth_store / "truth.npy").exists():
    ref = json.load(open(truth_store / "meta.json"))["species"]
    truth = np.load(truth_store / "truth.npy")
    truth = truth.reshape(-1, truth.shape[-1])
    unknown = np.load(truth_store / "unknown.npy").reshape(-1)
    col = {s: i for i, s in enumerate(species)}
    ok = ~unknown
    y = truth[ok].astype(np.float32)
    annotated_removed = [s for s in ref if s in col and drop[col[s]] and truth[:, ref.index(s)].sum() > 0]
    print("ANNOTATED species removed by the range filter (should be empty):", annotated_removed)
    for tag, arr in (("before", flat), ("after", masked.reshape(-1, masked.shape[-1]).astype(np.float32))):
        a = arr[ok]
        present = [c for c in range(y.shape[1]) if y[:, c].sum() >= 5]
        ap = [
            average_precision_score(y[:, c], a[:, col[ref[c]]] if ref[c] in col else np.zeros(len(y))) for c in present
        ]
        known = np.array([col[s] for s in ref if s in col])
        yk = np.zeros((len(y), len(species)), dtype=bool)
        yk[:, known] = y[:, [i for i, s in enumerate(ref) if s in col]] > 0
        q = {"cmAP_annotated_species": float(np.mean(ap))}
        for thr in (0.1, 0.3, 0.5):
            hit = (
                a >= thr
            )  # precision over ALL store classes: a label for a never-annotated species is a false positive
            q[f"precision@{thr}"] = float((hit & yk).sum() / max(1, hit.sum()))
            q[f"recall@{thr}"] = float((hit & yk).sum() / max(1, yk.sum()))
            q[f"labels_per_half@{thr}"] = float(hit.sum(1).mean())
        quality[tag] = q
        print("QUALITY", tag, json.dumps(q))
    quality["annotated_species_removed"] = annotated_removed
meta.update(
    {
        "range_filter": {
            "range_maps": str(RM),
            "buffer_km": BUFFER_KM,
            "removed": [s for s, d in zip(species, drop, strict=False) if d],
            "n_with_map": int(has_map.sum()),
            "quality": quality,
        },
        "masked_from": str(src),
    }
)
if COMPACT_MIN > 0:
    peak = masked.reshape(-1, masked.shape[-1]).astype(np.float32).max(0)
    cols = np.flatnonzero(peak >= COMPACT_MIN)
    np.save(out / "probs.npy", np.ascontiguousarray(masked[:, :, cols]))
    meta["species_all_n"] = len(species)
    meta["species"] = [species[c] for c in cols]
    print(f"compacted to {len(cols)} of {len(species)} classes (peak >= {COMPACT_MIN})")
json.dump(meta, open(out / "meta.json", "w"), indent=1)
print("wrote", out)
