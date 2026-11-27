# ruff: noqa: E501, E741
"""An AVEX official model (default esp_aves2_effnetb0_all) on the cached validation windows of the fast evaluation.

Same windows and metrics as eval_perch2_reference.py / eval_fastmode.py: repertoire validation sets (group-aware
call-type retrieval), Giant Otters call types, BEANS-Zero unseen-taxa clips at a matched task size.
The cached windows are 5 s at 32 kHz; they are resampled to the model's sample rate. Embedding = feature map averaged
over frequency and time (CNN) or over time (transformer). Writes ~/esp-data-dev/perch2/<model>_reference_eval.json.
Usage: python eval_avex_reference.py [model_name]      (env AVEX_REF_MODEL also works)
"""

import glob
import json
import os
import sys

import numpy as np
import torch
import torchaudio
from sklearn.metrics import roc_auc_score

from avex import load_model

NAME = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("AVEX_REF_MODEL", "esp_aves2_effnetb0_all")
CACHE = os.path.expanduser("~/esp-data-dev/perch2/eval_cache")
dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK") or 8))
model = load_model(NAME, return_features_only=True, device=dev).eval()
SR = int(
    getattr(getattr(model, "audio_processor", None), "sr", 0)
    or getattr(getattr(model, "audio_config", None), "sample_rate", 16000)
    or 16000
)
print("model", NAME, "| device", dev, "| model sample rate", SR, flush=True)


@torch.no_grad()
def embed(windows: np.ndarray, bs: int = 32) -> np.ndarray:
    out = []
    for s in range(0, len(windows), bs):
        wav = torch.from_numpy(np.ascontiguousarray(windows[s : s + bs]).astype(np.float32) / 32767.0)
        if SR != 32000:
            wav = torchaudio.functional.resample(wav, 32000, SR)
        f = model(wav.to(dev))
        f = f[0] if isinstance(f, (list, tuple)) else f
        f = f.float().mean(dim=(2, 3)) if f.dim() == 4 else (f.float().mean(dim=1) if f.dim() == 3 else f.float())
        out.append(f.cpu().numpy())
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


res: dict = {"model": NAME, "sample_rate": SR, "repertoire": {}}
for fp in sorted(glob.glob(f"{CACHE}/rep_*_cap300_32000_160000.npy")):
    name = os.path.basename(fp)[4:].split("_cap300")[0]
    labels = json.load(open(fp[:-4] + ".json"))
    ok = [i for i, lab in enumerate(labels) if lab]
    emb = embed(np.load(fp, mmap_mode="r"))
    r = group_retrieval(emb[ok], [labels[i][0] for i in ok], [labels[i][1] for i in ok])
    res["repertoire"][name] = r
    res["embedding_dim"] = int(emb.shape[1])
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
    f"REPERTOIRE MEAN ({len(v)} sets) ROC-AUC={res['repertoire_mean']['retrieval_roc_auc']:.4f} balanced P@1={res['repertoire_mean']['p_at_1_balanced']:.4f} | dim {res.get('embedding_dim')}",
    flush=True,
)
fp = f"{CACHE}/giant_otters_32000_160000.npy"
if os.path.exists(fp):
    labels = json.load(open(fp[:-4] + ".json"))
    ok = [i for i, lab in enumerate(labels) if lab]
    emb = embed(np.load(fp, mmap_mode="r"))[ok]
    lab = [labels[i][0] for i in ok]
    res["otters"] = group_retrieval(emb, lab, [str(i) for i in range(len(lab))])
    print(f"otters call types (evaluation set) ROC-AUC={res['otters']['retrieval_roc_auc']:.4f}", flush=True)
fp = f"{CACHE}/beans_zero_unseen_32000_160000.npy"
if os.path.exists(fp):
    info = json.load(open("configs/data_configs/perch2/beans_zero_unseen_labels.json"))
    labels = json.load(open(fp[:-4] + ".json"))
    emb = embed(np.load(fp, mmap_mode="r"))
    res["bz_reference"] = {}
    for tag, keep in (("all_birds", lambda l: info.get(l, {}).get("class") == "Aves"), ("all", lambda l: l in info)):
        idx = [i for i, lab in enumerate(labels) if lab and keep(lab[0])]
        r = matched_retrieval(emb[idx], [labels[i][0] for i in idx])
        res["bz_reference"][tag] = {**r, "n": len(idx)}
        print(
            f"bz {tag:10s} n={len(idx)} ROC-AUC={r.get('retrieval_roc_auc', float('nan')):.4f} P@1={r.get('p_at_1', float('nan')):.4f}",
            flush=True,
        )
json.dump(res, open(os.path.expanduser(f"~/esp-data-dev/perch2/{NAME}_reference_eval.json"), "w"), indent=1)
print("wrote", NAME)
