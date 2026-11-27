"""Fine-cluster study: results table (latest fastmode_eval_final_model.json per run).

Usage: python3 scripts/perch2/fineclusters_results.py <name> [<name> ...]   (glob patterns allowed)
Columns: POW cmAP, Dartmouth cmAP, unseen-species retrieval P@1, repertoire mean retrieval
ROC-AUC, held-out taxa (bz_unseen all_birds) retrieval ROC-AUC, val cmAP.
"""

import glob
import json
import os
import sys

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "runs/perch2/fast")


def get(d: dict, path: str) -> float:
    for k in path.split("."):
        if not isinstance(d, dict) or k not in d:
            return float("nan")
        d = d[k]
    return float(d) if isinstance(d, (int, float)) else float("nan")


names = []
for pat in sys.argv[1:]:
    names += sorted(os.path.basename(p.rstrip("/")) for p in glob.glob(f"{ROOT}/{pat}/"))
print(f"{'run':22s} {'pow':>6s} {'dart':>6s} {'hoP1':>6s} {'rep':>6s} {'bzAll':>6s} {'val':>6s}")
for n in names:
    ev = sorted(glob.glob(f"{ROOT}/{n}/*/fastmode_eval_final_model.json"))
    if not ev:
        print(f"{n:22s} (pending)")
        continue
    r = json.load(open(ev[-1]))
    vals = [
        get(r, "pow.species.cmAP"),
        get(r, "dart.species.cmAP"),
        get(r, "heldout.embedding.retrieval_precision_at_1"),
        get(r, "repertoire_mean.retrieval_roc_auc"),
        get(r, "bz_unseen.all_birds.all.retrieval_roc_auc"),
        get(r, "val.species.cmAP"),
    ]
    print(f"{n:22s} " + " ".join(f"{v:6.3f}" for v in vals))
