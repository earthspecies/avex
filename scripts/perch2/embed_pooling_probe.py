# ruff: noqa: E501, E741
"""Where does the information sit? Pooling / read-out variants of frozen multi-head B3 checkpoints (no training).

Hypothesis: with the token-level species head (multihead.species_pool: lme) the classifier reads single
time-frequency positions, so the MEAN-pooled embedding used for retrieval is not what the species loss shaped.
For each checkpoint the final feature map (B, C, F, T) is read out as:
  mean      mean over positions (the embedding used so far)
  gem3      generalised mean, p = 3 (on features clamped at 1e-6)
  max       max over positions
  lme       log-mean-exp over positions (the pooling of the species head)
  meanmax   [normalised mean, normalised max] concatenated
  logits    species logits as the embedding (what the head knows), top-256 PCA of them fitted on the other sets
and each with post-hoc variants fitted on the OTHER evaluation sets (never on the scored set):
  +c   centring          +w   PCA-whitening to 256 dims
Perch 2.0's saved embedding gets the same +c / +w treatment as a reference.

Scored with cosine retrieval on the cached windows: species sets (leave-one-out 1-NN accuracy, matched 10x5
retrieval ROC-AUC) and call-type sets (group-aware ROC-AUC, balanced P@1).
Writes ~/esp-data-dev/perch2/embed_compare/pooling_probe.json.
Env: PROBE_B3="name=gs://run/ckpt.pt;name2=..." (default: distilled B3, lme-head B3, mean-head B3).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import embed_space_compare as E  # noqa: E402

G = "gs://foundation-models/perch2-recreation"
DEFAULT = (
    f"b3_distilled_lme={G}/multihead_recipe_b3kd/2026-11-29_06-26-48/final_model.pt;"
    f"b3_lme={G}/multihead_recipe_b3lme/2026-11-29_06-26-53/final_model.pt;"
    f"b3_meanhead={G}/multihead_recipe_b3ref/2026-11-29_13-37-31/final_model.pt"
)
SPECIES_SETS = ("heldout_species", "beans_zero_unseen")


@torch.no_grad()
def readouts(fn, win: np.ndarray, bs: int = 64) -> dict[str, np.ndarray]:  # noqa: ANN001
    model, dev = fn.model, fn.device
    grabbed: dict = {}
    hook = model.model.features.register_forward_hook(lambda _m, _i, o: grabbed.__setitem__("f", o))
    out: dict[str, list] = {}
    for s in range(0, len(win), bs):
        wav = torch.from_numpy(np.ascontiguousarray(win[s : s + bs])).float().div_(32767.0).to(dev)
        o = model(wav)
        f = grabbed["f"].float().flatten(2)  # (B, C, N)
        r = {
            "mean": f.mean(2),
            "gem3": f.clamp(min=1e-6).pow(3).mean(2).pow(1 / 3),
            "max": f.amax(2),
            "lme": torch.logsumexp(f, 2) - float(np.log(f.size(2))),
            "logits": o["species"].float(),
        }
        r["meanmax"] = torch.cat([torch.nn.functional.normalize(r["mean"], dim=1), torch.nn.functional.normalize(r["max"], dim=1)], 1)
        for k, v in r.items():
            out.setdefault(k, []).append(v.cpu().numpy().astype(np.float32))
    hook.remove()
    return {k: np.concatenate(v) for k, v in out.items()}


def score(e: np.ndarray, name: str, meta: list) -> dict:
    from sklearn.metrics import roc_auc_score

    e = E.norm(e)
    if name in SPECIES_SETS:
        lab = np.array([x[0] for x in meta])
        cnt = {c: (lab == c).sum() for c in np.unique(lab)}
        keep = np.array([cnt[c] >= 2 for c in lab])
        e2, l2 = e[keep], lab[keep]
        r = {"nn1": float((l2[E.loo_nn(e2)] == l2).mean())}
        r["auc"] = E.matched_retrieval(e2, l2).get("matched_roc_auc")
        return r
    ct = np.array([str(x[0]) for x in meta])
    grp = np.array([str(x[1]) if len(x) > 1 else str(i) for i, x in enumerate(meta)])
    s = e @ e.T
    aucs, hit = [], {}
    for i in range(len(ct)):
        other = grp != grp[i]
        pos = (ct == ct[i]) & other
        if pos.sum() == 0 or (other & ~pos).sum() == 0:
            continue
        aucs.append(roc_auc_score(pos[other], s[i, other]))
        hit.setdefault(ct[i], []).append(float(ct[other][s[i, other].argmax()] == ct[i]))
    return {"auc": float(np.mean(aucs)), "p1": float(np.mean([np.mean(v) for v in hit.values()]))}


def posthoc(embs: dict[str, np.ndarray], target: str) -> dict[str, np.ndarray]:
    """Variants of embs[target] with statistics fitted on all the other sets."""
    fit = np.concatenate([E.norm(v) for k, v in embs.items() if k != target])
    x = E.norm(embs[target])
    mu = fit.mean(0)
    out = {"": x, "+c": x - mu}
    u, s, vt = np.linalg.svd(fit - mu, full_matrices=False)
    d = min(256, vt.shape[0])
    out["+w"] = ((x - mu) @ vt[:d].T) / (s[:d] / np.sqrt(len(fit) - 1) + 1e-6)
    return out


def main() -> None:
    meta = {s: E.load_set(s)[1] for s in E.SETS}
    res: dict = {}
    # Perch 2.0 reference from the saved embeddings
    perch = {s: np.load(E.OUT / f"emb_perch2_{s}.npy").astype(np.float32) for s in E.SETS}
    res["perch2"] = {"mean": {s: {v: score(x, s, meta[s]) for v, x in posthoc(perch, s).items()} for s in E.SETS}}
    for item in filter(None, os.environ.get("PROBE_B3", DEFAULT).split(";")):
        name, path = item.split("=", 1)
        fn = E.b3_embedder(path.rsplit("/", 1)[0], path.rsplit("/", 1)[1])
        ro: dict[str, dict[str, np.ndarray]] = {}
        for s in E.SETS:
            for k, v in readouts(fn, E.load_set(s)[0]).items():
                ro.setdefault(k, {})[s] = v
            print("read", name, s, flush=True)
        res[name] = {k: {s: {v: score(x, s, meta[s]) for v, x in posthoc(embs, s).items()} for s in E.SETS} for k, embs in ro.items()}
        del fn
        json.dump(res, open(E.OUT / "pooling_probe.json", "w"), indent=1)
        print("scored", name, flush=True)
    json.dump(res, open(E.OUT / "pooling_probe.json", "w"), indent=1)
    # compact table: mean over call-type sets, and the two species sets
    ct_sets = [s for s in E.SETS if s not in SPECIES_SETS]
    print(f"{'model':22s}{'readout':10s}{'bz nn1':>8s}{'bz auc':>8s}{'ho nn1':>8s}{'ho auc':>8s}{'ct auc':>8s}{'ct p1':>8s}")
    for m, d in res.items():
        for k, per in d.items():
            for v in ("", "+c", "+w"):
                bz, ho = per["beans_zero_unseen"][v], per["heldout_species"][v]
                ca = np.mean([per[s][v]["auc"] for s in ct_sets])
                cp = np.mean([per[s][v]["p1"] for s in ct_sets])
                print(f"{m:22s}{k + v:10s}{bz['nn1']:8.3f}{bz['auc']:8.3f}{ho['nn1']:8.3f}{ho['auc']:8.3f}{ca:8.3f}{cp:8.3f}")
    print("DONE", Path(E.OUT / "pooling_probe.json"), flush=True)


if __name__ == "__main__":
    main()
