"""Merge the XenoMAE zero-shot result files and print the soundscape table next to the baseline (pure Python).

Usage: python3 xenomae_zeroshot_table.py <baseline fastmode_eval json> <xenomae json> [more xenomae jsons ...]
"""

import json
import sys

base = json.load(open(sys.argv[1]))
xm: dict = {"birdset": {}}
for fp in sys.argv[2:]:
    r = json.load(open(fp))
    for k in ("pow", "dart"):
        if k in r:
            xm[k] = r[k]
    xm["birdset"].update(r.get("birdset", {}))
M = ("cmAP", "AUROC", "top1", "top1_in_set")


def row(tag: str, d: dict) -> str:
    return f"{tag:34s} " + " ".join(f"{d.get(m, float('nan')):.3f}" for m in M) + f"  classes={d.get('n_classes_scored', '-')}"


print(f"{'':34s} cmAP  AUROC top1  top1_in_set")
for s in ("HSN", "NBP", "NES", "PER", "POW", "SNE", "SSW", "UHH"):
    b = base["birdset"].get(s, {}).get("species")
    x = xm["birdset"].get(s, {})
    print(s)
    if b:
        print(row("  baseline (species head)", b))
    for key in ("xc", "xc_on_baseline_classes"):
        if key in x:
            print(row(f"  XenoMAE [{key}]", x[key]))
for label, sets in (("7 sets (no POW)", ["HSN", "NBP", "NES", "PER", "SNE", "SSW", "UHH"]), ("8 sets", ["HSN", "NBP", "NES", "PER", "POW", "SNE", "SSW", "UHH"])):
    have = [s for s in sets if s in xm["birdset"]]
    mean = lambda ds: {m: sum(d[m] for d in ds) / len(ds) for m in M}  # noqa: E731
    print(f"MEAN {label} over {len(have)} sets: {have}")
    print(row("  baseline", mean([base["birdset"][s]["species"] for s in have])))
    for key in ("xc", "xc_on_baseline_classes"):
        print(row(f"  XenoMAE [{key}]", mean([xm["birdset"][s][key] for s in have])))
for k in ("pow", "dart"):
    if k in xm:
        print(k)
        print(row("  baseline (species head)", base[k]["species"]))
        print(row("  XenoMAE", xm[k]["xc"]))
for s, x in xm["birdset"].items():
    print(s, "unmapped:", x.get("unmapped_codes"), "| mapped to units without audio:", x.get("mapped_to_units_without_training_audio"),
          "| fuzzy:", x.get("fuzzy_mapped"))
