# ruff: noqa: DOC201, E501
"""Hawaii focal-target arms of the PAM fine-tune experiment: species checklist and data check.

  checklist (sound-event-detection env: geopandas + alp-data GBIFConverter)
      Species of the src03 label map that occur in the Hawaiian Islands =
        (a) iNaturalist geomodel 2.35 range map intersects the main Hawaiian Islands (the range-map source of the
            Xeno-Canto/iNat pseudolabels and of the PAM geo prior), OR
        (b) a BirdSet UHH species (Zenodo 7078499 species.csv, mapped to our names incl. synonyms).
      -> ROOT/hawaii_species.json {"species": [...], "range_map": [...], "uhh": [...], "boxes": [...]}
  check RUN_CONFIG (avex env, CPU)
      Builds the train/val loaders of RUN_CONFIG exactly as `avex train` does (the focus filter logs per-definition
      counts: species / region matches and kept rows), prints head sizes, num_sources, dataset length, steps per epoch
      at the global batch, and pulls a few batches.

Hawaiian Islands boxes (lat_min, lat_max, lon_min, lon_max): main islands Niihau-Hawaii plus a margin.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(os.path.expanduser(os.environ.get("ROOT", "~/esp-data-dev/perch2/pam")))
BOXES = [[18.8, 22.4, -160.4, -154.7]]
# BirdSet UHH / Zenodo 7078499 species.csv (eBird 2021 scientific names) -> our label-map names where they differ
UHH = ["Loxops coccineus", "Himatione sanguinea", "Hydrobates castro", "Francolinus francolinus", "Callipepla californica",
       "Alectoris chukar", "Estrilda astrild", "Chasiempis sandwichensis", "Pternistis erckelii", "Chlorodrepanis virens",
       "Loxops mana", "Branta sandvicensis", "Buteo solitarius", "Pterodroma sandwichensis", "Haemorhous mexicanus",
       "Drepanis coccinea", "Horornis diphone", "Lophura leucomelanos", "Garrulax canorus", "Cardinalis cardinalis",
       "Myadestes obscurus", "Loxioides bailleui", "Leiothrix lutea", "Alauda arvensis", "Zosterops japonicus",
       "Meleagris gallopavo", "Crithagra mozambica"]
SYNONYMS = {"Drepanis coccinea": "Vestiaria coccinea", "Hydrobates castro": "Oceanodroma castro",
            "Pternistis erckelii": "Francolinus erckelii", "Crithagra mozambica": "Serinus mozambicus"}


def checklist() -> None:
    import glob

    import geopandas as gpd
    import shapely
    from alp_data.discover import GBIFConverter

    sys.path.insert(0, str(Path(__file__).parent))
    from xenomae_pseudolabels import RANGE_MAPS

    names = json.load(open(ROOT / "smoke_all_species.json"))["species"]  # the src03 species label map, in index order
    need = set(names)
    region = shapely.union_all([shapely.box(lo0, la0, lo1, la1) for la0, la1, lo0, lo1 in BOXES])
    conv = GBIFConverter()
    hit: set[str] = set()
    with_map: set[str] = set()
    for f in sorted(glob.glob(f"{RANGE_MAPS}/*.gpkg")):
        g = gpd.read_file(f)
        g = g.to_crs("EPSG:4326") if g.crs is not None and str(g.crs) != "EPSG:4326" else g
        for name, geom in zip(g["name"], g.geometry, strict=False):
            try:
                info, ok = conv(name)
            except Exception:  # noqa: BLE001
                ok = False
            gb = info["canonicalName"] if ok else None
            if gb in need and geom is not None:
                with_map.add(gb)
                if shapely.intersects(shapely.make_valid(geom), region):
                    hit.add(gb)
        print(f"{os.path.basename(f)}: {len(hit)} Hawaii species so far", flush=True)
    uhh = []
    for s in UHH:
        s2 = s if s in need else SYNONYMS.get(s)
        if s2 in need:
            uhh.append(s2)
        else:
            print("UHH species not in the label map:", s, flush=True)
    allsp = sorted(hit | set(uhh))
    out = {"species": allsp, "range_map": sorted(hit), "uhh": sorted(uhh), "boxes": BOXES,
           "n_label_map": len(names), "n_with_range_map": len(with_map)}
    json.dump(out, open(ROOT / "hawaii_species.json", "w"), indent=1)
    print(f"Hawaii checklist: {len(allsp)} species ({len(hit)} by range map, {len(uhh)} UHH, "
          f"{len(set(uhh) - hit)} UHH-only); {len(with_map)} of {len(names)} label-map species have a range map", flush=True)
    print("UHH-only:", sorted(set(uhh) - hit), flush=True)


def check(run_config: str) -> None:
    import torch

    from avex.configs import RunConfig
    from avex.data.dataset import build_dataloaders

    cfg = RunConfig.from_sources(yaml_file=run_config, cli_args=())
    train_dl, val_dl, _ = build_dataloaders(cfg, device="cpu")
    mh = train_dl.dataset.metadata.get("multihead") or {}
    world = int(os.environ.get("WORLD", "4"))
    n = len(train_dl.dataset)
    gb = cfg.training_params.batch_size * world
    print(f"CHECK head_sizes={mh.get('head_sizes')} num_sources={mh.get('num_sources')} stats={mh.get('stats')}", flush=True)
    print(f"CHECK train items per epoch={n} (repeat={getattr(train_dl.dataset, 'repeat', 1)}), global batch {gb} -> "
          f"{n // gb} steps/epoch, {n // gb * cfg.training_params.train_epochs} steps total; val items={len(val_dl.dataset)}", flush=True)
    t = torch.tensor(train_dl.dataset.ds._data._df["mh_species"].to_numpy()) if hasattr(train_dl.dataset.ds._data, "_df") else None
    if t is not None:
        print(f"CHECK distinct species in train rows: {int(torch.unique(t[t >= 0]).numel())}", flush=True)
    for i, b in enumerate(train_dl):
        sp = b.get("mh_species")
        soft = b.get("mh_soft_only")
        print(f"CHECK batch {i}: raw_wav {tuple(b['raw_wav'].shape)} labelled species {int((sp >= 0).sum()) if sp is not None else 'n/a'}"
              f" PAM items {int(soft.sum()) if soft is not None else 0} audioset rows {int((b['mh_audioset'].sum(1) > 0).sum())}", flush=True)
        if i >= int(os.environ.get("BATCHES", "4")):
            break
    print("CHECK OK", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "checklist":
        checklist()
    elif sys.argv[1] == "check":
        check(sys.argv[2])
    else:
        raise SystemExit(__doc__)
