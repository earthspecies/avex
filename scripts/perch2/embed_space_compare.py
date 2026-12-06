# ruff: noqa: E501, E741
"""Embedding-space comparison: our best CNN (distilled EfficientNet-B3) vs Google Perch 2.0 (and AVEX esp_aves2_effnetb0_all
as a reference), within and across species.

Both models are EfficientNet-B3 backbones with a 1536-d mean-pooled embedding, so the two spaces are directly
comparable. Runs on a CPU node (or T4) over the cached fixed evaluation windows (int16, 5 s at 32 kHz):

  across species  heldout_species    100 bird species x 10 clips (never in OUR training; Perch 2.0 has likely seen them)
                  beans_zero_unseen  337 taxa, 1-73 clips each (BEANS-Zero unseen-taxa clips; seen by Perch 2.0)
  within species  rep_<5 sets>       call type + group (individual / colony / site) labels, one species each
                  giant_otters       call types

Analyses (embeddings L2-normalised, cosine geometry):
  across  leave-one-out 1-NN species accuracy, matched retrieval ROC-AUC (10 classes x 5), silhouette, K-means
          NMI, between/within variance ratio; taxonomy: is a species' nearest other species in the same genus /
          family / order, and the ROC-AUC of centroid similarity for same- vs different-genus/family pairs
  within  call-type group-aware retrieval ROC-AUC + balanced P@1 (positives from other groups only), variance
          explained (eta^2) by call type vs by group, 1-NN shares call type / shares group, effective dimension
  cross   linear CKA between the two models and mean 10-NN overlap (Jaccard)
Figures: t-SNE of heldout_species (coloured by order) and of each repertoire set (coloured by call type).

Writes ~/esp-data-dev/perch2/embed_compare/{emb_<model>_<set>.npy, results.json, fig_*.png}.
Env: B3_RUN (gs:// or local run dir with config.yml, multihead_label_maps.json), B3_CKPT (final_model.pt).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

CACHE = Path(os.path.expanduser("~/esp-data-dev/perch2/eval_cache"))
OUT = Path(os.path.expanduser("~/esp-data-dev/perch2/embed_compare"))
OUT.mkdir(parents=True, exist_ok=True)
TAX = json.load(open("configs/data_configs/perch2/train_taxonomy.json"))
B3_RUN = os.environ.get("B3_RUN", "gs://foundation-models/perch2-recreation/multihead_recipe_b3kd/2026-11-29_06-26-48")
B3_CKPT = os.environ.get("B3_CKPT", "final_model.pt")
NTHREADS = int(os.environ.get("SLURM_CPUS_PER_TASK") or len(os.sched_getaffinity(0)))
REP = ["rep_bearded_capuchin", "rep_duponts_lark_calls", "rep_monk_parakeet", "rep_plains_zebra", "rep_rana_sierrae"]
SETS = {
    "heldout_species": "heldout_species_32000_160000",
    "beans_zero_unseen": "beans_zero_unseen_32000_160000",
    **{r: f"{r}_cap300_32000_160000" for r in REP},
    "giant_otters": "giant_otters_32000_160000",
}


def load_set(name: str) -> tuple[np.ndarray, list]:
    f = SETS[name]
    return np.load(CACHE / f"{f}.npy", mmap_mode="r"), json.load(open(CACHE / f"{f}.json"))


# ------------------------------------------------------------------ models
def perch_embedder():  # noqa: ANN201
    import onnxruntime as ort
    from huggingface_hub import hf_hub_download

    so = ort.SessionOptions()
    so.intra_op_num_threads, so.inter_op_num_threads = NTHREADS, 1
    sess = ort.InferenceSession(hf_hub_download("justinchuby/Perch-onnx", "perch_v2.onnx"), sess_options=so, providers=["CPUExecutionProvider"])

    def embed(win: np.ndarray, bs: int = 32) -> np.ndarray:
        out = []
        for s in range(0, len(win), bs):
            wav = np.ascontiguousarray(win[s : s + bs]).astype(np.float32) / 32767.0
            out.append(sess.run(["embedding"], {"inputs": wav})[0])
        return np.concatenate(out).astype(np.float32)

    return embed


def avex_b0_embedder():  # noqa: ANN201
    """AVEX official esp_aves2_effnetb0_all (16 kHz; 1280-d feature map averaged over frequency and time)."""
    import torch
    import torchaudio

    from avex import load_model

    torch.set_num_threads(NTHREADS)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model("esp_aves2_effnetb0_all", return_features_only=True, device=dev).eval()
    sr = int(getattr(getattr(model, "audio_processor", None), "sr", 0) or getattr(getattr(model, "audio_config", None), "sample_rate", 16000) or 16000)
    print("effnetb0_all loaded on", dev, "| sample rate", sr, flush=True)

    @torch.no_grad()
    def embed(win: np.ndarray, bs: int = 64) -> np.ndarray:
        out = []
        for s in range(0, len(win), bs):
            wav = torch.from_numpy(np.ascontiguousarray(win[s : s + bs]).astype(np.float32) / 32767.0)
            if sr != 32000:
                wav = torchaudio.functional.resample(wav, 32000, sr)
            f = model(wav.to(dev))
            f = f[0] if isinstance(f, (list, tuple)) else f
            f = f.float().mean(dim=(2, 3)) if f.dim() == 4 else (f.float().mean(dim=1) if f.dim() == 3 else f.float())
            out.append(f.cpu().numpy())
        return np.concatenate(out).astype(np.float32)

    return embed


def b3_embedder(run: str = B3_RUN, ckpt: str = B3_CKPT):  # noqa: ANN201
    import torch
    import yaml

    import avex.data.dataset  # noqa: F401  registers the custom transforms (parse_json_list, multihead_targets) the run config uses
    from avex.configs import RunConfig
    from avex.models.get_model import get_model

    torch.set_num_threads(NTHREADS)
    local = Path(f"/scratch/{os.environ.get('USER', 'user')}/embed_compare_{os.environ.get('SLURM_JOB_ID', 'local')}/{Path(run).name}_{Path(ckpt).stem}")
    local.mkdir(parents=True, exist_ok=True)
    for f in ("config.yml", "multihead_label_maps.json", ckpt):
        if not (local / f).exists():
            src = f"{run.rstrip('/')}/{f}"
            if src.startswith("gs://"):
                subprocess.run(["gsutil", "-q", "cp", src, str(local / f)], check=True)
            else:
                subprocess.run(["cp", src, str(local / f)], check=True)
    raw = yaml.safe_load(open(local / "config.yml"))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    raw["model_spec"]["device"] = dev
    raw["model_spec"]["audio_config"].setdefault("extra_config", {})
    raw["model_spec"]["audio_config"]["extra_config"]["train_repeats"] = None
    raw["num_workers"] = 0
    cfg = RunConfig.model_validate(raw)
    mh = (cfg.model_spec.extra_config or {}).get("multihead", {})
    mh["compile_backbone"] = False
    n_species = len(json.load(open(local / "multihead_label_maps.json"))["species"])
    model = get_model(cfg.model_spec, num_classes=n_species).to(dev)
    state = torch.load(local / ckpt, map_location="cpu", weights_only=False)
    state = state.get("model_state_dict", state)
    res = model.load_state_dict({k.removeprefix("module.").replace("_orig_mod.", ""): v for k, v in state.items()}, strict=False)
    print("B3 loaded", run, ckpt, "on", dev, "| missing:", len(res.missing_keys), res.missing_keys[:5], "| unexpected:", len(res.unexpected_keys), flush=True)
    model.kd_embed_output = False  # the native 1536-d mean-pooled backbone embedding (as Perch 2.0), not the KD projection
    model.eval()

    @torch.no_grad()
    def embed(win: np.ndarray, bs: int = 64) -> np.ndarray:
        out = []
        for s in range(0, len(win), bs):
            wav = torch.from_numpy(np.ascontiguousarray(win[s : s + bs])).float().div_(32767.0).to(dev)
            out.append(model(wav)["embedding"].float().cpu().numpy())
        return np.concatenate(out).astype(np.float32)

    embed.model, embed.device = model, dev  # for scripts that need more than the pooled embedding
    return embed


# ------------------------------------------------------------------ metrics
def norm(e: np.ndarray) -> np.ndarray:
    e = e - 0.0
    return e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-9)


def eff_dim(e: np.ndarray) -> float:
    """Participation ratio of the covariance spectrum: (sum lambda)^2 / sum lambda^2."""
    x = e - e.mean(0)
    s = np.linalg.svd(x, compute_uv=False) ** 2
    return float(s.sum() ** 2 / (s**2).sum())


def eta2(e: np.ndarray, lab: np.ndarray) -> float:
    """Share of total variance explained by the label (trace of between-class scatter / total scatter)."""
    mu = e.mean(0)
    tot = ((e - mu) ** 2).sum()
    btw = sum((lab == c).sum() * ((e[lab == c].mean(0) - mu) ** 2).sum() for c in np.unique(lab))
    return float(btw / tot)


def loo_nn(e: np.ndarray) -> np.ndarray:
    s = e @ e.T
    np.fill_diagonal(s, -np.inf)
    return s.argmax(1)


def matched_retrieval(e: np.ndarray, lab: np.ndarray, K: int = 10, M: int = 5, draws: int = 200) -> dict:
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(0)
    classes = [c for c in np.unique(lab) if (lab == c).sum() >= M]
    if len(classes) < K:
        return {}
    idx = {c: np.flatnonzero(lab == c) for c in classes}
    aucs, p1 = [], []
    for _ in range(draws):
        pick = rng.choice(len(classes), K, replace=False)
        rows = np.concatenate([rng.choice(idx[classes[c]], M, replace=False) for c in pick])
        y = np.repeat(np.arange(K), M)
        s = e[rows] @ e[rows].T
        np.fill_diagonal(s, -np.inf)
        same, off = y[:, None] == y[None, :], ~np.eye(len(rows), dtype=bool)
        aucs.append(np.mean([roc_auc_score(same[i][off[i]], s[i][off[i]]) for i in range(len(rows))]))
        p1.append(float((y[s.argmax(1)] == y).mean()))
    return {"matched_roc_auc": float(np.mean(aucs)), "matched_p_at_1": float(np.mean(p1)), "n_classes": len(classes)}


def across(e: np.ndarray, species: list[str]) -> dict:
    from sklearn.cluster import KMeans
    from sklearn.metrics import normalized_mutual_info_score, roc_auc_score, silhouette_score

    lab = np.array(species)
    cnt = Counter(species)
    keep = np.array([cnt[s] >= 2 for s in species])
    e2, l2 = e[keep], lab[keep]
    nn = loo_nn(e2)
    r = {"n": int(keep.sum()), "n_species": len(set(l2)), "loo_1nn_species_acc": float((l2[nn] == l2).mean())}
    r.update(matched_retrieval(e2, l2))
    r["silhouette_species"] = float(silhouette_score(e2, l2, metric="cosine"))
    km = KMeans(len(set(l2)), n_init=4, random_state=0).fit(e2)
    r["kmeans_nmi"] = float(normalized_mutual_info_score(l2, km.labels_))
    r["eta2_species"] = eta2(e2, l2)
    r["eff_dim"] = eff_dim(e2)
    # taxonomy on species centroids (species with >= 3 clips and a known taxonomy)
    sp = [s for s in sorted(cnt) if cnt[s] >= 3 and s in TAX]
    if len(sp) >= 10:
        c = norm(np.stack([e[lab == s].mean(0) for s in sp]))
        sim = c @ c.T
        np.fill_diagonal(sim, -np.inf)
        nn_sp = sim.argmax(1)
        iu = np.triu_indices(len(sp), 1)
        for rank in ("genus", "family", "order"):
            t = np.array([TAX[s][rank] for s in sp])
            share = [(t == t[i]).sum() > 1 for i in range(len(sp))]  # has another species of the same taxon in the set
            if sum(share) >= 5:
                r[f"nearest_species_same_{rank}"] = float(np.mean([t[nn_sp[i]] == t[i] for i in range(len(sp)) if share[i]]))
                r[f"n_species_with_{rank}_mate"] = int(sum(share))
            same = (t[:, None] == t[None, :])[iu]
            if 0 < same.sum() < len(same):
                r[f"centroid_auc_same_{rank}"] = float(roc_auc_score(same, sim[iu]))
        r["n_species_taxonomy"] = len(sp)
    return r


def within(e: np.ndarray, rows: list) -> dict:
    from sklearn.metrics import roc_auc_score

    ct = np.array([str(x[0]) for x in rows])
    grp = np.array([str(x[1]) if len(x) > 1 else str(i) for i, x in enumerate(rows)])
    s = e @ e.T
    aucs, hit = [], {}
    for i in range(len(ct)):
        other = grp != grp[i]
        pos = (ct == ct[i]) & other
        if pos.sum() == 0 or (other & ~pos).sum() == 0:
            continue
        aucs.append(roc_auc_score(pos[other], s[i, other]))
        hit.setdefault(ct[i], []).append(float(ct[other][s[i, other].argmax()] == ct[i]))
    nn = loo_nn(e)
    has_groups = len(set(grp)) < len(grp)
    r = {
        "n": len(ct),
        "n_calltypes": len(set(ct)),
        "n_groups": len(set(grp)) if has_groups else None,
        "calltype_roc_auc_other_groups": float(np.mean(aucs)) if aucs else None,
        "calltype_p_at_1_balanced_other_groups": float(np.mean([np.mean(v) for v in hit.values()])) if hit else None,
        "nn_same_calltype": float((ct[nn] == ct).mean()),
        "eta2_calltype": eta2(e, ct),
        "eff_dim": eff_dim(e),
    }
    if has_groups:
        r["nn_same_group"] = float((grp[nn] == grp).mean())
        r["eta2_group"] = eta2(e, grp)
        # chance level for the same-group NN rate (random neighbour)
        c = Counter(grp)
        r["nn_same_group_chance"] = float(sum(v * (v - 1) for v in c.values()) / (len(grp) * (len(grp) - 1)))
    c = Counter(ct)
    r["nn_same_calltype_chance"] = float(sum(v * (v - 1) for v in c.values()) / (len(ct) * (len(ct) - 1)))
    return r


def cka(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a - a.mean(0), b - b.mean(0)
    return float(np.linalg.norm(a.T @ b) ** 2 / (np.linalg.norm(a.T @ a) * np.linalg.norm(b.T @ b)))


def knn_overlap(a: np.ndarray, b: np.ndarray, k: int = 10) -> float:
    def nbrs(e: np.ndarray) -> np.ndarray:
        s = e @ e.T
        np.fill_diagonal(s, -np.inf)
        return np.argsort(-s, axis=1)[:, :k]

    na, nb = nbrs(a), nbrs(b)
    return float(np.mean([len(set(x) & set(y)) / len(set(x) | set(y)) for x, y in zip(na, nb)]))


# ------------------------------------------------------------------ main
def main() -> None:
    models = {"perch2": perch_embedder, "b3_distilled": b3_embedder, "effnetb0_all": avex_b0_embedder}
    # EXTRA_B3="name=gs://run_dir/checkpoint.pt;name2=..." adds more multi-head B3 checkpoints (e.g. stage-2 epochs)
    for item in filter(None, os.environ.get("EXTRA_B3", "").split(";")):
        nm, path = item.split("=", 1)
        models[nm] = (lambda r=path.rsplit("/", 1)[0], c=path.rsplit("/", 1)[1]: b3_embedder(r, c))
    emb: dict[str, dict[str, np.ndarray]] = {m: {} for m in models}
    meta = {s: load_set(s)[1] for s in SETS}
    for m, make in models.items():
        fn = None
        for s in SETS:
            p = OUT / f"emb_{m}_{s}.npy"
            if p.exists():
                emb[m][s] = np.load(p)
                continue
            fn = fn or make()
            t0 = time.time()
            win, _ = load_set(s)
            emb[m][s] = fn(win)
            np.save(p, emb[m][s].astype(np.float16))
            print(f"embedded {m} {s}: {emb[m][s].shape} in {time.time() - t0:.0f}s", flush=True)

    res: dict = {"b3_run": B3_RUN, "b3_ckpt": B3_CKPT, "across": {}, "within": {}, "cross_model": {}}
    for s in SETS:
        e = {m: norm(emb[m][s].astype(np.float32)) for m in models}
        if s in ("heldout_species", "beans_zero_unseen"):
            sp = [x[0] for x in meta[s]]
            res["across"][s] = {m: across(e[m], sp) for m in models}
        else:
            res["within"][s] = {m: within(e[m], meta[s]) for m in models}
        names = list(models)
        res["cross_model"][s] = {  # all pairs
            f"{a}~{b}": {"linear_cka": cka(e[a], e[b]), "knn10_jaccard": knn_overlap(e[a], e[b])}
            for i, a in enumerate(names) for b in names[i + 1 :]
        }
        print(s, json.dumps({k: res[k].get(s) for k in ("across", "within", "cross_model")}, indent=1), flush=True)
    json.dump(res, open(OUT / os.environ.get("RESULTS_NAME", "results.json"), "w"), indent=1)

    if os.environ.get("NO_FIGS") == "1":
        print("DONE (no figures)", OUT, flush=True)
        return
    # ---- figures (t-SNE)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.manifold import TSNE

    def tsne(x: np.ndarray) -> np.ndarray:
        return TSNE(2, metric="cosine", init="pca", perplexity=min(30, len(x) // 4), random_state=0).fit_transform(x)

    figsets = [("heldout_species", "order")] + [(r, "calltype") for r in REP] + [("giant_otters", "calltype")]
    for s, how in figsets:
        if how == "order":
            lab = [TAX.get(x[0], {}).get("order", "?") for x in meta[s]]
        else:
            lab = [str(x[0]) for x in meta[s]]
        top = [c for c, _ in Counter(lab).most_common(10)]
        lab = np.array([l if l in top else "other" for l in lab])
        fig, axs = plt.subplots(1, len(models), figsize=(6.2 * len(models) + 1, 6), squeeze=False)
        axs = axs[0]
        for ax, m in zip(axs, models):
            xy = tsne(norm(emb[m][s].astype(np.float32)))
            for c in top + ["other"]:
                k = lab == c
                if k.any():
                    ax.scatter(xy[k, 0], xy[k, 1], s=6, alpha=0.7, label=c, c="lightgrey" if c == "other" else None)
            ax.set_title(f"{m} — {s}")
            ax.set_xticks([])
            ax.set_yticks([])
        axs[-1].legend(fontsize=7, markerscale=2, loc="center left", bbox_to_anchor=(1, 0.5))
        fig.tight_layout()
        fig.savefig(OUT / f"fig_tsne_{s}{os.environ.get('FIG_SUFFIX', '')}.png", dpi=110)
        plt.close(fig)
        print("figure", s, flush=True)
    print("DONE", OUT, flush=True)


if __name__ == "__main__":
    sys.exit(main())
