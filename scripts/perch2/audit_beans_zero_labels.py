# ruff: noqa: ANN001, ANN201, E501
"""BEANS-Zero unseen labels: GBIF canonical name, taxonomy, and whether each is (still) in a training label space.

Writes configs/data_configs/perch2/beans_zero_unseen_labels.json:
  {label: {"level": species|genus|family, "canonical": ..., "class": ..., "order": ..., "family": ..., "genus": ...,
           "n_clips": ..., "in_recipe_labels": bool, "in_baseline_labels": bool, "in_removed_291": bool}}
"""

import glob
import json
import os
from collections import Counter

import pandas as pd
from alp_data.dataset import DatasetConfig, dataset_from_config
from alp_data.discover import GBIFConverter

conv = GBIFConverter()
aud = json.load(open(os.path.expanduser("~/esp-data-dev/perch2/unseen_split_audit.json")))
removed = set(aud["removed"])


def label_map(pattern):
    fps = sorted(glob.glob(pattern))
    return set(json.load(open(fps[-1]))["species"]) if fps else set()


recipe = label_map("runs/perch2/multihead_recipe_v1/*/multihead_label_maps.json")
base = label_map("runs/perch2/multihead_phase1_pseudo_bce/*/multihead_label_maps.json")
print("label spaces: recipe", len(recipe), "baseline", len(base))
out = {}
for level in ("species", "genus", "family"):
    ds, _ = dataset_from_config(
        DatasetConfig(dataset_name="beans_zero", split=f"unseen-{level}-sci", sample_rate=32000)
    )
    df = ds._data
    df = df._df if hasattr(df, "_df") else df
    df = df.to_pandas() if hasattr(df, "to_pandas") else pd.DataFrame(df)
    counts = Counter(df["output"].astype(str))
    for lab, n in counts.items():
        try:
            info, ok = conv(lab)
        except Exception:  # noqa: BLE001
            info, ok = {}, False
        can = info.get("canonicalName") if ok else None
        names = {lab, can} - {None}
        out[lab] = {
            "level": level,
            "canonical": can,
            "n_clips": n,
            **{k: (info.get(k) if ok else None) for k in ("class", "order", "family", "genus")},
            "in_recipe_labels": bool(names & recipe),
            "in_baseline_labels": bool(names & base),
            "in_removed_291": bool(names & removed),
        }
    sub = [v for v in out.values() if v["level"] == level]
    print(
        f"\n{level}: {len(sub)} labels, {sum(v['n_clips'] for v in sub)} clips | GBIF-resolved {sum(v['canonical'] is not None for v in sub)}"
        f" | renamed by GBIF {sum(1 for k, v in out.items() if v['level'] == level and v['canonical'] not in (None, k))}"
        f" | in removed-291 (by either name) {sum(v['in_removed_291'] for v in sub)}"
        f" | STILL in recipe label space {sum(v['in_recipe_labels'] for v in sub)} | in baseline label space {sum(v['in_baseline_labels'] for v in sub)}"
    )
    print("  class make-up (labels):", dict(Counter(str(v["class"]) for v in sub)))
    print(
        "  class make-up (clips):",
        dict(
            Counter({c: sum(v["n_clips"] for v in sub if str(v["class"]) == c) for c in {str(v["class"]) for v in sub}})
        ),
    )
    leak = [(k, v["canonical"], v["n_clips"]) for k, v in out.items() if v["level"] == level and v["in_recipe_labels"]]
    print("  labels still trainable in the recipe run (leak):", leak[:20])
    absent = [
        k for k, v in out.items() if v["level"] == level and not v["in_removed_291"] and not v["in_recipe_labels"]
    ]
    print(f"  labels never in our training data ({len(absent)}):", absent[:12])
    ok5 = [v for v in sub if v["n_clips"] >= 5 and not v["in_recipe_labels"]]
    print(
        f"  usable classes (>=5 clips, not in recipe labels): {len(ok5)}; of which Aves {sum(v['class'] == 'Aves' for v in ok5)}"
    )
json.dump(out, open("configs/data_configs/perch2/beans_zero_unseen_labels.json", "w"), indent=1)
print("wrote", len(out))
