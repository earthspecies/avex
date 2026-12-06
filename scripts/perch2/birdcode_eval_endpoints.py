# ruff: noqa: B023, DOC201, E501
"""BirdCODE (the pseudolabeller) on our fast-mode endpoints, step 2 of 2 (avex env; GPU only for the calibration part).

Step 1 (scripts/perch2/birdcode_eval_scores.py, sound-event-detection env) wrote BirdCODE's per-window scores for the
cached evaluation windows of scripts/perch2/eval_fastmode.py. Here BirdCODE's label space (9,422 GBIF canonical bird
names) is mapped by exact name onto OUR species label map (the reference run's multihead_label_maps.json), so the
eBird-code -> species mapping, the targets and every metric are exactly eval_fastmode.py's (functions copied below):
  BirdSet 8 test sets + POW-test_5s + Dartmouth dev : cmAP / AUROC / top-1 / F1 (+ top1_in_set on BirdSet)
  embeddings (ConvNeXt backbone mean): POW, otters, held-out 100 species, repertoire sets, BEANS-Zero unseen birds
Classes BirdCODE does not have score a constant (logit -20): it cannot predict them (counted in "uncovered").
Two BirdCODE clip scores are reported: ``pooled`` (its own clip protocol: tempered pooling of frame probabilities)
and ``max`` (max frame probability = its detection score).

Calibration (CALIB=1, default): window-level detection precision / recall on POW-test_5s and Dartmouth dev for
BirdCODE (max frame prob) and for our XenoMAE checkpoints (sigmoid of the species logit), on the classes both label
spaces share. For each checkpoint the XenoMAE threshold whose precision matches BirdCODE's at 0.40 is reported.

Usage: python birdcode_eval_endpoints.py <scores dir> <reference run dir> [<ckpt path> ...]
Writes ~/esp-data-dev/perch2/birdcode_eval/endpoints.json
"""

from __future__ import annotations

import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from avex.evaluation.clustering import eval_clustering
from avex.evaluation.retrieval import eval_retrieval

CFG_DIR = "configs/data_configs/perch2"
CACHE = Path(os.path.expanduser(os.environ.get("AVEX_EVAL_CACHE", "~/esp-data-dev/perch2/eval_cache")))
OUT = Path(os.path.expanduser("~/esp-data-dev/perch2/birdcode_eval"))
SCORES = Path(sys.argv[1])
REF_RUN = Path(sys.argv[2])
CKPTS = sys.argv[3:]
BIRDSET_SETS = ["HSN", "NBP", "NES", "PER", "POW", "SNE", "SSW", "UHH"]
REP_SETS = ["bearded_capuchin", "duponts_lark_calls", "monk_parakeet", "plains_zebra", "rana_sierrae"]
BZ_K, BZ_M, BZ_DRAWS = 10, 5, 200
LOW = -20.0

species_map: dict[str, int] = json.load(open(REF_RUN / "multihead_label_maps.json"))["species"]
n_species = len(species_map)
bc_classes: list[str] = json.load(open(SCORES / "classes.json"))
bc_cols = np.array([j for j, c in enumerate(bc_classes) if c in species_map])
our_cols = np.array([species_map[bc_classes[j]] for j in bc_cols])
covered = np.zeros(n_species, dtype=bool)
covered[our_cols] = True
POW_FILE = json.load(open(f"{CFG_DIR}/fastmode_pow_species.json"))
OUT.mkdir(parents=True, exist_ok=True)
results: dict = {
    "birdcode_classes": len(bc_classes),
    "birdcode_classes_in_our_label_map": int(len(bc_cols)),
    "reference_label_map": str(REF_RUN),
}
print(f"BirdCODE classes {len(bc_classes)}, {len(bc_cols)} in our label map ({n_species} species)", flush=True)


def load_scores(name: str) -> dict[str, np.ndarray]:
    z = np.load(SCORES / f"{name}.npz")
    return {k: z[k] for k in z.files}


def to_logits(p: np.ndarray) -> np.ndarray:
    """BirdCODE probabilities (N, C_bc) -> logits in OUR label space (N, n_species); uncovered classes = LOW."""
    out = np.full((len(p), n_species), LOW, dtype=np.float32)
    q = np.clip(p[:, bc_cols].astype(np.float32), 1e-6, 1 - 1e-6)
    out[:, our_cols] = np.log(q) - np.log1p(-q)
    return out


# ------------------------------------------------------------- metric functions (as in eval_fastmode.py)
def multihot(labels: list, index: dict[str, int], width: int) -> tuple[np.ndarray, np.ndarray]:
    y = np.zeros((len(labels), width), dtype=np.float32)
    ok = np.zeros(len(labels), dtype=bool)
    for i, labs in enumerate(labels):
        if labs is None:
            continue
        ok[i] = True
        for lab in labs:
            if lab in index:
                y[i, index[lab]] = 1.0
    return y, ok


def species_metrics(logits: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Multi-label (soundscape) version of eval_fastmode.species_metrics with a BCE (sigmoid) head."""
    pos = y.sum(0)
    ap_cls = [c for c in range(y.shape[1]) if pos[c] > 0]
    auc_cls = [c for c in ap_cls if pos[c] < len(y)]
    cmap = float(np.mean([average_precision_score(y[:, c], logits[:, c]) for c in ap_cls]))
    auroc = float(np.mean([roc_auc_score(y[:, c], logits[:, c]) for c in auc_cls]))
    labelled = y.sum(1) > 0
    top = logits.argmax(1)
    top1 = float(y[labelled, top[labelled]].mean())
    prob = torch.sigmoid(torch.from_numpy(logits)).numpy()
    f1 = float(f1_score(y[:, ap_cls], (prob >= 0.5)[:, ap_cls], average="macro", zero_division=0))
    return {
        "cmAP": cmap,
        "AUROC": auroc,
        "top1": top1,
        "F1": f1,
        "n_classes_scored": len(ap_cls),
        "n_classes_uncovered_by_birdcode": int(sum(1 for c in ap_cls if not covered[c])),
    }


def embedding_metrics(emb: np.ndarray, y: np.ndarray) -> dict[str, float]:
    y = y[:, y.sum(0) > 0]  # same metrics, without the empty label columns (14,748-wide label matrices are slow)
    labelled = y.sum(1) > 0
    e, yl = torch.from_numpy(emb[labelled].astype(np.float32)), torch.from_numpy(y[labelled])
    res = dict(eval_retrieval(e, yl.float()))
    single = y.sum(1) == 1
    res.update(eval_clustering(torch.from_numpy(emb[single].astype(np.float32)), torch.from_numpy(y[single].argmax(1))))
    keys = ("retrieval_roc_auc", "retrieval_precision_at_1", "clustering_nmi", "clustering_ari")
    return {k: float(v) for k, v in res.items() if k in keys}


def ebird_code_index(codes: set[str]) -> tuple[dict[str, int], dict[str, str]]:
    from avex.data.ebird_taxonomy import load as load_ebird

    synonyms = {"Corthylio calendula": "Regulus calendula", "Dryobates villosus": "Leuconotopicus villosus"}
    t21, t25 = load_ebird("v2021"), load_ebird("v2025")
    by_epithet: dict[str, list[str]] = {}
    for name in species_map:
        parts = name.split()
        if len(parts) == 2:
            by_epithet.setdefault(parts[1], []).append(name)
    index, how = {}, {}
    for c in sorted(codes):
        cands = [(t.get(c) or {}).get("sci_name") for t in (t21, t25)]
        cands = [x for x in cands if x]
        cands += [synonyms[x] for x in cands if x in synonyms]
        hit = next((x for x in cands if x in species_map), None)
        if hit is None and cands:
            same = by_epithet.get(cands[0].split()[-1], [])
            if len(same) == 1:
                hit, how[c] = same[0], f"epithet match: {cands[0]} -> {same[0]}"
        if hit is not None:
            index[c] = species_map[hit]
    return index, how


def group_retrieval(emb: np.ndarray, labels: list[str], groups: list[str]) -> dict[str, float]:
    e = torch.nn.functional.normalize(torch.from_numpy(emb.astype(np.float32)), dim=1)
    sim = (e @ e.T).numpy()
    lab, grp = np.array(labels), np.array(groups)
    aucs, hit = [], {}
    for i in range(len(lab)):
        other = grp != grp[i]
        pos = (lab == lab[i]) & other
        if pos.sum() == 0 or (other & ~pos).sum() == 0:
            continue
        aucs.append(roc_auc_score(pos[other], sim[i, other]))
        hit.setdefault(lab[i], []).append(float(lab[other][sim[i, other].argmax()] == lab[i]))
    return {
        "retrieval_roc_auc": float(np.mean(aucs)),
        "p_at_1_balanced": float(np.mean([np.mean(v) for v in hit.values()])),
        "n_queries": len(aucs),
        "n_types": len(hit),
    }


def matched_retrieval(emb: np.ndarray, labels: list[str], rng: np.random.Generator) -> dict[str, float]:
    lab = np.array(labels)
    classes = [c for c in sorted(set(labels)) if (lab == c).sum() >= BZ_M]
    if len(classes) < BZ_K:
        return {"n_classes_ge_m": len(classes)}
    e = torch.nn.functional.normalize(torch.from_numpy(emb.astype(np.float32)), dim=1).numpy()
    idx = {c: np.flatnonzero(lab == c) for c in classes}
    aucs, p1s = [], []
    for _ in range(BZ_DRAWS):
        pick = rng.choice(len(classes), BZ_K, replace=False)
        rows = np.concatenate([rng.choice(idx[classes[c]], BZ_M, replace=False) for c in pick])
        y = np.repeat(np.arange(BZ_K), BZ_M)
        sim = e[rows] @ e[rows].T
        np.fill_diagonal(sim, -np.inf)
        same = y[:, None] == y[None, :]
        off = ~np.eye(len(rows), dtype=bool)
        aucs.append(np.mean([roc_auc_score(same[i][off[i]], sim[i][off[i]]) for i in range(len(rows))]))
        p1s.append(float((y[sim.argmax(1)] == y).mean()))
    return {
        "retrieval_roc_auc": float(np.mean(aucs)),
        "roc_auc_sd": float(np.std(aucs)),
        "p_at_1": float(np.mean(p1s)),
        "p_at_1_sd": float(np.std(p1s)),
        "n_classes_ge_m": len(classes),
    }


def labels_of(name: str) -> list:
    return json.load(open(CACHE / f"{name}_32000_160000.json"))


def both_heads(sc: dict, y: np.ndarray, ok: np.ndarray) -> dict:
    return {kind: species_metrics(to_logits(sc[kind][ok]), y) for kind in ("pooled", "max")}


# ------------------------------------------------------------- parts
def part_pow() -> None:  # noqa: D103
    codes = labels_of("pow_test5s")
    sc = load_scores("pow_test5s")
    code_index = {c: species_map[n] for c, n in POW_FILE["ebird_to_canonical"].items() if n in species_map}
    y, ok = multihot(codes, code_index, n_species)
    y = y[ok]
    res = {"n": int(len(y)), "n_labelled": int((y.sum(1) > 0).sum()), **both_heads(sc, y, ok)}
    res["embedding"] = embedding_metrics(sc["emb"][ok], y)
    results["pow"] = res
    print("pow", json.dumps({k: res[k] for k in ("pooled", "max")}), flush=True)


def part_birdset() -> None:
    results["birdset"] = {}
    for name in BIRDSET_SETS:
        tag = f"birdset_{name.lower()}_test5s_max40000"
        codes = labels_of(tag)
        sc = load_scores(tag)
        all_codes = {c for labs in codes if labs for c in labs}
        code_index, how = ebird_code_index(all_codes)
        y, ok = multihot(codes, code_index, n_species)
        y = y[ok]
        res = {"n": int(len(y)), "n_labelled": int((y.sum(1) > 0).sum()), "codes": len(all_codes),
               "unmapped_codes": sorted(all_codes - set(code_index)), "fuzzy_mapped": how}
        cols = np.flatnonzero(y.sum(0) > 0)
        lab = y.sum(1) > 0
        for kind in ("pooled", "max"):
            lg = to_logits(sc[kind][ok])
            res[kind] = species_metrics(lg, y)
            res[kind]["top1_in_set"] = float(y[lab][:, cols][np.arange(int(lab.sum())), lg[lab][:, cols].argmax(1)].mean())
        results["birdset"][name] = res
        print(f"birdset {name}", json.dumps({k: res[k] for k in ("pooled", "max")}), flush=True)


def part_dart() -> None:
    manifest = json.load(open(f"{CFG_DIR}/dartmouth_eval_manifest.json"))
    labels = labels_of("dartmouth_dev")
    sc = load_scores("dartmouth_dev")
    y, ok = multihot(labels, species_map, n_species)
    y = y[ok]
    res = {"n": int(len(y)), "n_known_species": int((y.sum(0) > 0).sum()), **both_heads(sc, y, ok)}
    cols = [species_map[s] for s in POW_FILE["species"] if s in species_map and y[:, species_map[s]].sum() > 0]
    lg = to_logits(sc["pooled"][ok])
    res["pooled_species_pow"] = species_metrics(lg[:, cols], y[:, cols]) if cols else None
    # (the unseen-species embedding part of eval_fastmode is empty for full-scale label maps; kept out)
    res["manifest_species"] = len(manifest["species"])
    results["dart"] = res
    print("dart", json.dumps({k: res[k] for k in ("pooled", "max")}), flush=True)


def part_embeddings() -> None:
    # otters
    labels = labels_of("giant_otters")
    sc = load_scores("giant_otters")
    types = sorted({lab[0] for lab in labels if lab})
    y, ok = multihot(labels, {t: i for i, t in enumerate(types)}, len(types))
    ok &= y.sum(1) > 0
    results["otters"] = {"n": int(ok.sum()), "n_types": len(types), "embedding": embedding_metrics(sc["emb"][ok], y[ok])}
    print("otters", results["otters"], flush=True)
    # held-out 100 bird species (no exclusion: our full-scale label maps contain all of them, so eval_fastmode
    # reports n=0 for our models; BirdCODE's own label space is reported alongside)
    labels = labels_of("heldout_species")
    sc = load_scores("heldout_species")
    names = sorted({lab[0] for lab in labels if lab})
    y, ok = multihot(labels, {s: i for i, s in enumerate(names)}, len(names))
    ok &= y.sum(1) > 0
    results["heldout"] = {"n": int(ok.sum()), "n_species": len(names), "n_species_in_birdcode_labels": sum(s in set(bc_classes) for s in names),
                          "embedding": embedding_metrics(sc["emb"][ok], y[ok])}
    print("heldout", results["heldout"], flush=True)
    # repertoire validation sets
    results["repertoire"] = {}
    for ds in REP_SETS:
        tag = f"rep_{ds}_cap300"
        if not (SCORES / f"{tag}.npz").exists():
            continue
        labels = labels_of(tag)
        sc = load_scores(tag)
        okr = [i for i, lab in enumerate(labels) if lab]
        r = group_retrieval(sc["emb"][okr], [labels[i][0] for i in okr], [labels[i][1] for i in okr])
        r["n"] = len(okr)
        results["repertoire"][ds] = r
    vals = list(results["repertoire"].values())
    if vals:
        results["repertoire_mean"] = {"retrieval_roc_auc": float(np.mean([v["retrieval_roc_auc"] for v in vals])),
                                      "p_at_1_balanced": float(np.mean([v["p_at_1_balanced"] for v in vals])), "n_sets": len(vals)}
        print("repertoire", results["repertoire_mean"], flush=True)
    # BEANS-Zero unseen birds: the fixed all_birds set of eval_fastmode for the REFERENCE label map (same clips)
    lab_info = json.load(open(f"{CFG_DIR}/beans_zero_unseen_labels.json"))
    labels = labels_of("beans_zero_unseen")
    sc = load_scores("beans_zero_unseen")
    trained = set(species_map)
    bc_set = set(bc_classes)
    idx = []
    for i, lab in enumerate(labels):
        if not lab or lab[0] not in lab_info:
            continue
        info = lab_info[lab[0]]
        if ({lab[0], info.get("canonical")} - {None}) & trained:
            continue
        if info.get("class") == "Aves":
            idx.append(i)
    labs = [labels[i][0] for i in idx]
    in_bc = sorted({s for s in labs if s in bc_set or (lab_info[s].get("canonical") in bc_set)})
    results["bz_unseen"] = {"all_birds": {"n": len(idx), "n_species": len(set(labs)),
                                          "n_species_in_birdcode_labels": len(in_bc),
                                          "all": matched_retrieval(sc["emb"][idx], labs, np.random.default_rng(0))}}
    print("bz all_birds", results["bz_unseen"], flush=True)


# ------------------------------------------------------------- calibration
def calibrate() -> None:
    import yaml

    import avex.data.dataset  # noqa: F401  (registers the custom data transforms the run config uses)
    from avex.configs import RunConfig
    from avex.models.get_model import get_model

    sets = {"pow": ("pow_test5s", None), "dart": ("dartmouth_dev", None)}
    truth, vocab = {}, {}
    code_index = {c: species_map[n] for c, n in POW_FILE["ebird_to_canonical"].items() if n in species_map}
    y, ok = multihot(labels_of("pow_test5s"), code_index, n_species)
    truth["pow"], vocab["pow"] = (y, ok), np.array(sorted(code_index.values()))
    y, ok = multihot(labels_of("dartmouth_dev"), species_map, n_species)
    manifest = json.load(open(f"{CFG_DIR}/dartmouth_eval_manifest.json"))
    truth["dart"], vocab["dart"] = (y, ok), np.array(sorted(species_map[s] for s in manifest["species"] if s in species_map))
    bc = {k: to_logits(load_scores(n)["max"]) for k, (n, _) in sets.items()}

    def pr(scores: dict[str, np.ndarray], thr: float, restrict: bool) -> dict[str, float]:
        tp = fp = npos = 0
        for k in sets:
            y, ok = truth[k]
            cols = vocab[k] if restrict else np.flatnonzero(covered)
            cols = cols[covered[cols]]  # classes both models can predict
            p = 1 / (1 + np.exp(-scores[k][ok][:, cols]))
            t = y[ok][:, cols] > 0
            hit = p >= thr
            tp += int((hit & t).sum())
            fp += int((hit & ~t).sum())
            npos += int(t.sum())
        return {"precision": tp / max(1, tp + fp), "recall": tp / max(1, npos), "detections": tp + fp}

    grid = [round(x, 2) for x in np.arange(0.05, 0.96, 0.05)]
    cal: dict = {"birdcode": {str(t): {"in_vocab": pr(bc, t, True), "all_classes": pr(bc, t, False)} for t in grid}}
    for ck in CKPTS:
        run_dir = Path(ck).parent
        raw = yaml.safe_load(open(run_dir / "config.yml"))
        raw["model_spec"]["device"] = "cuda" if torch.cuda.is_available() else "cpu"
        mh = raw["model_spec"].setdefault("extra_config", {}).setdefault("multihead", {})
        mh.update(compile_backbone=False, num_sources=0, source_head=False)
        cfg = RunConfig.model_validate(raw)
        model = get_model(cfg.model_spec, num_classes=n_species)
        state = torch.load(ck, map_location="cpu", weights_only=False, mmap=True)
        state = {k.removeprefix("module."): v for k, v in state.get("model_state_dict", state).items()}
        own = model.state_dict()
        model.load_state_dict({k: v for k, v in state.items() if k in own and own[k].shape == v.shape}, strict=False)
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        model = model.to(dev).eval()
        xm = {}
        for k, (name, _) in sets.items():
            w = np.load(CACHE / f"{name}_32000_160000.npy", mmap_mode="r")
            outs = []
            for s in range(0, len(w), 256):
                x = torch.from_numpy(np.ascontiguousarray(w[s : s + 256])).float().div(32767.0).to(dev)
                with torch.no_grad(), torch.autocast(dev, dtype=torch.bfloat16):
                    outs.append(model(x)["species"].float().cpu().numpy())
            xm[k] = np.concatenate(outs)
        del model
        torch.cuda.empty_cache()
        tag = f"{run_dir.name}/{Path(ck).name}"
        cal[tag] = {str(t): {"in_vocab": pr(xm, t, True), "all_classes": pr(xm, t, False)} for t in grid}
        fine = [round(x, 3) for x in np.arange(0.05, 0.99, 0.01)]
        for mode in ("in_vocab", "all_classes"):
            target = cal["birdcode"]["0.4"][mode]["precision"]
            curve = [(t, pr(xm, t, mode == "in_vocab")) for t in fine]
            match = next(((t, m) for t, m in curve if m["precision"] >= target), curve[-1])
            cal[tag][f"match_birdcode_0.40_{mode}"] = {"birdcode": cal["birdcode"]["0.4"][mode], "threshold": match[0], **match[1]}
            print(f"calib {tag} {mode}: BirdCODE@0.40 {cal['birdcode']['0.4'][mode]} -> XenoMAE thr {match[0]} {match[1]}", flush=True)
        # per-set AP of the shared classes, for the checkpoint choice
        for k in sets:
            y, ok = truth[k]
            cols = vocab[k][covered[vocab[k]]]
            cols = cols[y[ok][:, cols].sum(0) > 0]
            cal[tag][f"{k}_cmAP_shared"] = float(np.mean([average_precision_score(y[ok][:, c], xm[k][ok][:, c]) for c in cols]))
            cal["birdcode"][f"{k}_cmAP_shared_max"] = float(np.mean([average_precision_score(y[ok][:, c], bc[k][ok][:, c]) for c in cols]))
    results["calibration"] = cal


random.seed(0)
for part in os.environ.get("PARTS", "pow,birdset,dart,embeddings,calib").split(","):
    try:
        {"pow": part_pow, "birdset": part_birdset, "dart": part_dart, "embeddings": part_embeddings, "calib": calibrate}[part]()
    except Exception as exc:  # noqa: BLE001
        import traceback

        traceback.print_exc()
        print(f"PART {part} FAILED: {exc!r}"[:400], flush=True)
    json.dump(results, open(OUT / "endpoints.json", "w"), indent=1)

if "birdset" in results:
    for kind in ("pooled", "max"):
        s7 = [k for k in BIRDSET_SETS if k != "POW" and k in results["birdset"]]
        b = results["birdset"]
        print(
            f"BIRDCODE {kind}: BirdSet 7-set (no POW) cmAP {np.mean([b[k][kind]['cmAP'] for k in s7]):.3f} "
            f"AUROC {np.mean([b[k][kind]['AUROC'] for k in s7]):.3f} top1 {np.mean([b[k][kind]['top1'] for k in s7]):.3f} "
            f"top1_in_set {np.mean([b[k][kind]['top1_in_set'] for k in s7]):.3f} | "
            f"POW cmAP {results.get('pow', {}).get(kind, {}).get('cmAP', float('nan')):.3f} "
            f"Dart cmAP {results.get('dart', {}).get(kind, {}).get('cmAP', float('nan')):.3f}"
        )
print("wrote", OUT / "endpoints.json")
