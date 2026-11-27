# ruff: noqa: B007, E501, F841
"""Fine-cluster study, step 2 (CPU job): cluster each species' training recordings into sub-classes.

Reads ~/esp-data-dev/perch2/fine_clusters/emb_<cell>/ (fineclusters_embed.py) and writes one
label file per variant to ~/esp-data-dev/perch2/fine_clusters/<cell>/<variant>/labels.parquet
(columns key, species, cluster: the ``fine_label_path`` input of the multihead_targets
transform), plus ~/esp-data-dev/perch2/fine_clusters/<cell>/summary.json with statistics.

Variant name: <enc>_<repr>_<kscheme>[_rand]
  enc      tier | full                 encoder whose embeddings are clustered
  repr     c0 (the event-centred crop 0) | mean (mean of the valid crops, L2-normalised first)
  kscheme  k2 k4 k8 k16 (fixed, capped at n_rec // MIN_PER_CLUSTER) | n40 (k = clip(round(n/40), 2, 16))
           | sil (k in 2..12 maximising the cosine silhouette)
  _rand    control: the same cluster SIZES per species, recordings assigned at random
           (a within-species permutation of the real labels)
K-means (k-means++, n_init 8) on L2-normalised embeddings after removing the species mean.

Statistics per variant: classes, per-species k, cluster sizes; agreement with the xeno-canto
coarse call type (NMI over recordings labelled exactly 'song' or exactly 'call', species with at
least 5 of each), with the data source (xc / inat / other), crop consistency (share of a
recording's other crops whose nearest centroid is the recording's cluster), and agreement
between the tier and full clusterings (ARI).

Usage: python scripts/perch2/fineclusters_cluster.py <cell> [<cell> ...]
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score

ROOT = Path(os.path.expanduser(os.environ.get("FC_ROOT", "~/esp-data-dev/perch2/fine_clusters")))
MIN_PER_CLUSTER = int(os.environ.get("MIN_PER_CLUSTER", "8"))
KSCHEMES = os.environ.get("KSCHEMES", "k2,k4,k8,k16,n40,sil").replace("+", ",").split(",")
REPRS = os.environ.get("REPRS", "c0,mean").replace("+", ",").split(",")
ENCS = os.environ.get("ENCS", "tier,full").replace("+", ",").split(",")
SUMMARY = os.environ.get("SUMMARY", "summary.json")


def norm(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def choose_k(scheme: str, x: np.ndarray, seed: int) -> int:
    n = len(x)
    cap = max(1, n // MIN_PER_CLUSTER)
    if scheme.startswith("k"):
        return max(1, min(int(scheme[1:]), cap))
    if scheme == "n40":
        return max(1, min(int(np.clip(round(n / 40), 2, 16)), cap))
    if scheme == "sil":
        best, best_k = -1.0, 1
        for k in range(2, min(12, cap) + 1):
            lab = KMeans(k, n_init=4, random_state=seed).fit_predict(x)
            s = silhouette_score(x, lab, metric="cosine")
            if s > best:
                best, best_k = s, k
        return best_k
    raise ValueError(scheme)


def run_cell(cell: str) -> None:
    src = ROOT / f"emb_{cell}"
    meta = pl.read_parquet(src / "meta.parquet")
    valid = np.load(src / "valid.npy")
    keep = valid[:, 0] | valid.any(1)
    species = meta["species"].to_list()
    keys = meta["key"].to_list()
    calltype = meta["calltype"].to_list()
    source = [k.split(":", 1)[0] for k in keys]
    sp_rows: dict[str, list[int]] = {}
    for i, s in enumerate(species):
        if keep[i]:
            sp_rows.setdefault(s, []).append(i)
    out_dir = ROOT / cell
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, dict] = {
        "_cell": {"rows": len(species), "rows_with_audio": int(keep.sum()), "species": len(sp_rows)}
    }
    labels_by_variant: dict[str, np.ndarray] = {}
    for enc in ENCS:
        emb = np.load(src / f"emb_{enc}.npy", mmap_mode="r")
        for rep in REPRS:
            t0 = time.time()
            if rep == "c0":
                x_all = norm(np.where(valid[:, :1, None], emb[:, 0:1].astype(np.float32), 0)[:, 0])
                # recordings whose crop 0 failed: use the mean of the other crops
                bad = ~valid[:, 0] & keep
            else:
                bad = np.zeros(len(species), dtype=bool)
            if rep == "mean" or bad.any():
                crops = norm(emb[:].astype(np.float32)) * valid[:, :, None]
                xm = norm(crops.sum(1))
                x_all = xm if rep == "mean" else np.where(bad[:, None], xm, x_all)
            crops_n = norm(emb[:].astype(np.float32))
            for scheme in KSCHEMES:
                name = f"{enc}_{rep}_{scheme}"
                lab = np.full(len(species), -1, dtype=np.int32)
                ks, nmi_ct, nmi_ct_rand, nmi_src, consist, consist_rand = [], [], [], [], [], []
                rng = np.random.default_rng(0)
                rand = np.full(len(species), -1, dtype=np.int32)
                for si, (s, rows) in enumerate(sorted(sp_rows.items())):
                    rows = np.asarray(rows)
                    x = x_all[rows]
                    mu = x.mean(0, keepdims=True)
                    xc = norm(x - mu)
                    k = choose_k(scheme, xc, si)
                    if k <= 1:
                        lab[rows] = 0
                        rand[rows] = 0
                        ks.append(1)
                        continue
                    km = KMeans(k, n_init=8, random_state=si).fit(xc)
                    lab[rows] = km.labels_
                    rand[rows] = rng.permutation(km.labels_)
                    ks.append(k)
                    # agreement with xeno-canto song / call
                    ct = np.array([calltype[i] for i in rows])
                    m = (ct == "song") | (ct == "call")
                    if (ct == "song").sum() >= 5 and (ct == "call").sum() >= 5:
                        nmi_ct.append(normalized_mutual_info_score(ct[m], km.labels_[m]))
                        nmi_ct_rand.append(normalized_mutual_info_score(ct[m], rand[rows][m]))
                    srcs = np.array([source[i] for i in rows])
                    if len(set(srcs)) > 1:
                        nmi_src.append(normalized_mutual_info_score(srcs, km.labels_))
                    # crop consistency: other valid crops -> nearest centroid
                    cen = norm(km.cluster_centers_)
                    for j in range(1, valid.shape[1]):
                        vj = valid[rows, j]
                        if vj.any():
                            cj = norm(crops_n[rows[vj], j] - mu)
                            near = (cj @ cen.T).argmax(1)
                            consist.append(np.c_[near == km.labels_[vj], near == rand[rows][vj]])
                cons = np.concatenate(consist) if consist else np.zeros((0, 2))
                for variant, lv in ((name, lab), (name + "_rand", rand)):
                    d = out_dir / variant
                    d.mkdir(exist_ok=True)
                    sel = lv >= 0
                    pl.DataFrame(
                        {
                            "key": [keys[i] for i in np.flatnonzero(sel)],
                            "species": [species[i] for i in np.flatnonzero(sel)],
                            "cluster": lv[sel],
                        }
                    ).write_parquet(d / f"labels.parquet.{os.getpid()}.tmp")
                    os.replace(
                        d / f"labels.parquet.{os.getpid()}.tmp", d / "labels.parquet"
                    )  # atomic: runs may be reading
                    labels_by_variant[variant] = lv
                sizes = np.concatenate(
                    [np.bincount(lab[np.asarray(r)]) for r in sp_rows.values() if (lab[np.asarray(r)] >= 0).all()]
                )
                summary[name] = {
                    "classes": int(sum(ks)),
                    "k_mean": float(np.mean(ks)),
                    "k_hist": {str(k): int(c) for k, c in zip(*np.unique(ks, return_counts=True), strict=True)},
                    "size_min": int(sizes.min()),
                    "size_median": float(np.median(sizes)),
                    "size_max": int(sizes.max()),
                    "frac_clusters_lt5": float((sizes < 5).mean()),
                    "nmi_calltype": float(np.mean(nmi_ct)) if nmi_ct else None,
                    "nmi_calltype_rand": float(np.mean(nmi_ct_rand)) if nmi_ct_rand else None,
                    "calltype_species": len(nmi_ct),
                    "nmi_source": float(np.mean(nmi_src)) if nmi_src else None,
                    "crop_consistency": float(cons[:, 0].mean()) if len(cons) else None,
                    "crop_consistency_rand": float(cons[:, 1].mean()) if len(cons) else None,
                }
                print(name, json.dumps(summary[name]), f"{time.time() - t0:.0f}s", flush=True)
    # agreement between encoders
    for rep in REPRS:
        for scheme in KSCHEMES:
            a, b = labels_by_variant.get(f"tier_{rep}_{scheme}"), labels_by_variant.get(f"full_{rep}_{scheme}")
            if a is None or b is None:
                continue
            aris = [adjusted_rand_score(a[r], b[r]) for r in sp_rows.values() if len(set(a[r])) > 1]
            summary[f"ari_tier_vs_full_{rep}_{scheme}"] = float(np.mean(aris)) if aris else None
    for scheme in KSCHEMES:
        for enc in ("tier", "full"):
            a, b = labels_by_variant.get(f"{enc}_c0_{scheme}"), labels_by_variant.get(f"{enc}_mean_{scheme}")
            if a is not None and b is not None:
                aris = [adjusted_rand_score(a[r], b[r]) for r in sp_rows.values() if len(set(a[r])) > 1]
                summary[f"ari_c0_vs_mean_{enc}_{scheme}"] = float(np.mean(aris)) if aris else None
    json.dump(summary, open(out_dir / SUMMARY, "w"), indent=1)
    print("WROTE", out_dir / SUMMARY, flush=True)


if __name__ == "__main__":
    for c in sys.argv[1:]:
        run_cell(c)
    print("ALL DONE", flush=True)
