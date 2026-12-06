# ruff: noqa: E501
"""BirdCODE on the A2O windows, step 2: map labels and compute eval_fastmode's ``a2o`` metrics.

Step 1 is scripts/perch2/birdcode_eval_scores.py (cache name a2o_v1_8520w). As in birdcode_eval_endpoints.py,
BirdCODE's classes (GBIF canonical names) are mapped by exact name onto OUR species label map (reference run), so
targets and metrics are those of eval_fastmode.part_a2o; classes BirdCODE lacks score a constant (logit -20).
A2O eBird codes -> our classes: eBird 2021/2025 scientific name, the known synonyms, a unique-epithet match, the
dataset's IOC name, then eval_fastmode.A2O_SYNONYMS (same order as eval_fastmode).

Usage: python birdcode_a2o_metrics.py <scores dir> <reference run dir> <manifest json> <out json>
"""

import json
import sys
from importlib import resources
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

SCORES, REF, MAN, OUT = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4]
LOW = -20.0
A2O_SYNONYMS = {
    "Trichoglossus moluccanus": "Trichoglossus haematodus",
    "Corcorax melanorhamphos": "Corcorax melanoramphos",
    "Artamus leucorynchus": "Artamus leucorhynchos",
    "Stizoptera bichenovii": "Taeniopygia bichenovii",
    "Cacomantis pallidus": "Heteroscenes pallidus",
    "Neophema bourkii": "Neopsephotus bourkii",
    "Taeniopygia guttata": "Taeniopygia castanotis",
}
species_map = json.load(open(REF / "multihead_label_maps.json"))["species"]
n_species = len(species_map)
bc_classes = json.load(open(SCORES / "classes.json"))
bc_cols = np.array([j for j, c in enumerate(bc_classes) if c in species_map])
our_cols = np.array([species_map[bc_classes[j]] for j in bc_cols])
covered = np.zeros(n_species, dtype=bool)
covered[our_cols] = True
man = json.load(open(MAN))
tax = {v: json.loads((resources.files("avex.data") / f"ebird_taxonomy_{v}.json").read_text()) for v in ("v2021", "v2025")}
syn = {"Corthylio calendula": "Regulus calendula", "Dryobates villosus": "Leuconotopicus villosus", "Drepanis coccinea": "Vestiaria coccinea"}
by_ep: dict[str, list[str]] = {}
for n in species_map:
    p = n.split()
    if len(p) == 2:
        by_ep.setdefault(p[1], []).append(n)


def code_to_class(c: str) -> int | None:
    cands = [x for x in [(tax[v].get(c) or {}).get("sci_name") for v in tax] if x]
    cands += [syn[x] for x in cands if x in syn]
    hit = next((x for x in cands if x in species_map), None)
    if hit is None and cands and len(by_ep.get(cands[0].split()[-1], [])) == 1:
        hit = by_ep[cands[0].split()[-1]][0]
    ioc = man["species"].get(c, {}).get("sci_ioc")
    if hit is None and ioc in species_map:
        hit = ioc
    if hit is None and A2O_SYNONYMS.get(ioc) in species_map:
        hit = A2O_SYNONYMS[ioc]
    return species_map[hit] if hit else None


def species_metrics(logits: np.ndarray, y: np.ndarray) -> dict:
    pos = y.sum(0)
    ap_cls = [c for c in range(y.shape[1]) if pos[c] > 0]
    auc_cls = [c for c in ap_cls if pos[c] < len(y)]
    lab = y.sum(1) > 0
    top = logits.argmax(1)
    cols = np.flatnonzero(pos > 0)
    prob = torch.sigmoid(torch.from_numpy(logits)).numpy()
    return {
        "cmAP": float(np.mean([average_precision_score(y[:, c], logits[:, c]) for c in ap_cls])),
        "AUROC": float(np.mean([roc_auc_score(y[:, c], logits[:, c]) for c in auc_cls])),
        "top1": float(y[lab, top[lab]].mean()),
        "F1": float(f1_score(y[:, ap_cls], (prob >= 0.5)[:, ap_cls], average="macro", zero_division=0)),
        "top1_in_set": float(y[lab][:, cols][np.arange(int(lab.sum())), logits[lab][:, cols].argmax(1)].mean()),
        "n_classes_scored": len(ap_cls),
        "n_classes_uncovered_by_birdcode": int(sum(1 for c in ap_cls if not covered[c])),
    }


z = np.load(SCORES / "a2o_v1_8520w.npz")
res = {"birdcode_classes": len(bc_classes), "reference_label_map": str(REF)}
for lset in man["label_sets"]:
    codes = [w["labels"][lset] for w in man["windows"]]
    idx = {c: k for c in {c for labs in codes for c in labs} if (k := code_to_class(c)) is not None}
    y = np.zeros((len(codes), n_species), dtype=np.float32)
    for i, labs in enumerate(codes):
        for c in labs:
            if c in idx:
                y[i, idx[c]] = 1
    r = {"n": len(codes), "codes_mapped": len(idx)}
    for kind in ("pooled", "max"):
        q = np.clip(z[kind][:, bc_cols].astype(np.float32), 1e-6, 1 - 1e-6)
        lg = np.full((len(q), n_species), LOW, dtype=np.float32)
        lg[:, our_cols] = np.log(q) - np.log1p(-q)
        r[kind] = species_metrics(lg, y)
        # also on the A2O classes BirdCODE covers only (uncovered constant columns would score AP = prevalence)
        cov_cols = [k for k in set(idx.values()) if covered[k] and y[:, k].sum() > 0]
        r[f"{kind}_covered_only"] = {
            "cmAP": float(np.mean([average_precision_score(y[:, k], lg[:, k]) for k in cov_cols])),
            "AUROC": float(np.mean([roc_auc_score(y[:, k], lg[:, k]) for k in cov_cols if y[:, k].sum() < len(y)])),
            "n_classes": len(cov_cols),
        }
    res[lset] = r
    print(lset, json.dumps(r))
json.dump(res, open(OUT, "w"), indent=1)
print("wrote", OUT)
