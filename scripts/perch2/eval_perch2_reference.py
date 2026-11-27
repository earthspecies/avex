# ruff: noqa: E501, E741
"""Google Perch 2.0 (ONNX) on the cached validation windows of the fast evaluation (CPU job).

Same windows and same metrics as scripts/perch2/eval_fastmode.py: the repertoire validation sets (group-aware
call-type retrieval), Giant Otters call types, and the BEANS-Zero unseen-taxa clips (matched-size retrieval; NOT
unseen for Perch 2.0, whose training data covers most of these species - an upper reference only).
Writes ~/esp-data-dev/perch2/perch2_reference_eval.json.
"""

import glob
import json
import os

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from sklearn.metrics import roc_auc_score

CACHE = os.path.expanduser("~/esp-data-dev/perch2/eval_cache")
so = ort.SessionOptions()
so.intra_op_num_threads = int(os.environ.get("SLURM_CPUS_PER_TASK") or len(os.sched_getaffinity(0)))
so.inter_op_num_threads = 1
sess = ort.InferenceSession(
    hf_hub_download("justinchuby/Perch-onnx", "perch_v2.onnx"), sess_options=so, providers=["CPUExecutionProvider"]
)


def embed(windows: np.ndarray, bs: int = 32) -> np.ndarray:
    out = []
    for s in range(0, len(windows), bs):
        wav = np.ascontiguousarray(windows[s : s + bs]).astype(np.float32) / 32767.0
        out.append(sess.run(["embedding"], {"inputs": wav})[0])
    return np.concatenate(out)


def norm(e: np.ndarray) -> np.ndarray:
    return e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-9)


def group_retrieval(emb: np.ndarray, labels: list, groups: list) -> dict:
    e = norm(emb)
    sim = e @ e.T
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
        "n": len(aucs),
        "n_types": len(hit),
    }


def matched_retrieval(emb: np.ndarray, labels: list, K: int = 10, M: int = 5, draws: int = 200) -> dict:
    rng = np.random.default_rng(0)
    lab = np.array(labels)
    classes = [c for c in sorted(set(labels)) if (lab == c).sum() >= M]
    if len(classes) < K:
        return {"n_classes_ge_m": len(classes)}
    e = norm(emb)
    idx = {c: np.flatnonzero(lab == c) for c in classes}
    aucs, p1s = [], []
    for _ in range(draws):
        pick = rng.choice(len(classes), K, replace=False)
        rows = np.concatenate([rng.choice(idx[classes[c]], M, replace=False) for c in pick])
        y = np.repeat(np.arange(K), M)
        sim = e[rows] @ e[rows].T
        np.fill_diagonal(sim, -np.inf)
        same, off = y[:, None] == y[None, :], ~np.eye(len(rows), dtype=bool)
        aucs.append(np.mean([roc_auc_score(same[i][off[i]], sim[i][off[i]]) for i in range(len(rows))]))
        p1s.append(float((y[sim.argmax(1)] == y).mean()))
    return {"retrieval_roc_auc": float(np.mean(aucs)), "p_at_1": float(np.mean(p1s)), "n_classes_ge_m": len(classes)}


res: dict = {"model": "Perch 2.0 (justinchuby/Perch-onnx perch_v2.onnx), 1536-d embedding", "repertoire": {}}
for fp in sorted(glob.glob(f"{CACHE}/rep_*_cap300_32000_160000.npy")):
    name = os.path.basename(fp)[4:].split("_cap300")[0]
    labels = json.load(open(fp[:-4] + ".json"))
    ok = [i for i, lab in enumerate(labels) if lab]
    emb = embed(np.load(fp, mmap_mode="r"))
    r = group_retrieval(emb[ok], [labels[i][0] for i in ok], [labels[i][1] for i in ok])
    res["repertoire"][name] = r
    print(
        f"rep {name:20s} n={r['n']} types={r['n_types']} ROC-AUC={r['retrieval_roc_auc']:.4f} balanced P@1={r['p_at_1_balanced']:.4f}",
        flush=True,
    )
v = list(res["repertoire"].values())
res["repertoire_mean"] = {
    "retrieval_roc_auc": float(np.mean([x["retrieval_roc_auc"] for x in v])),
    "p_at_1_balanced": float(np.mean([x["p_at_1_balanced"] for x in v])),
    "n_sets": len(v),
}
print(
    f"REPERTOIRE MEAN ({len(v)} sets) ROC-AUC={res['repertoire_mean']['retrieval_roc_auc']:.4f} balanced P@1={res['repertoire_mean']['p_at_1_balanced']:.4f}",
    flush=True,
)

fp = f"{CACHE}/giant_otters_32000_160000.npy"
if os.path.exists(fp):
    labels = json.load(open(fp[:-4] + ".json"))
    ok = [i for i, lab in enumerate(labels) if lab]
    emb = embed(np.load(fp, mmap_mode="r"))[ok]
    lab = [labels[i][0] for i in ok]
    r = group_retrieval(emb, lab, [str(i) for i in range(len(lab))])  # no groups: every clip its own group
    res["otters"] = r
    print(
        f"otters call types (evaluation set) ROC-AUC={r['retrieval_roc_auc']:.4f} balanced P@1={r['p_at_1_balanced']:.4f}",
        flush=True,
    )

fp = f"{CACHE}/beans_zero_unseen_32000_160000.npy"
if os.path.exists(fp):
    info = json.load(open("configs/data_configs/perch2/beans_zero_unseen_labels.json"))
    labels = json.load(open(fp[:-4] + ".json"))
    emb = embed(np.load(fp, mmap_mode="r"))
    res["bz_reference"] = {}
    for tag, keep in (
        ("all_birds", lambda l: info.get(l, {}).get("class") == "Aves"),
        ("all", lambda l: l in info),
        ("level_species", lambda l: info.get(l, {}).get("level") == "species"),
        ("level_genus", lambda l: info.get(l, {}).get("level") == "genus"),
        ("level_family", lambda l: info.get(l, {}).get("level") == "family"),
    ):
        idx = [i for i, lab in enumerate(labels) if lab and keep(lab[0])]
        r = matched_retrieval(emb[idx], [labels[i][0] for i in idx])
        res["bz_reference"][tag] = {**r, "n": len(idx)}
        print(
            f"bz {tag:14s} n={len(idx)} "
            + (f"ROC-AUC={r['retrieval_roc_auc']:.4f} P@1={r['p_at_1']:.4f}" if "p_at_1" in r else "too few classes"),
            flush=True,
        )
json.dump(res, open(os.path.expanduser("~/esp-data-dev/perch2/perch2_reference_eval.json"), "w"), indent=1)
print("wrote perch2_reference_eval.json")
