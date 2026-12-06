# ruff: noqa: E501
"""Call-type study, step 2 (CPU job): cluster each species' detected CALLS into call types.

Reads ~/esp-data-dev/perch2/fine_clusters/calls_<cell>/ (callclusters_embed.py) and writes, per
variant, ~/esp-data-dev/perch2/fine_clusters/<cell>/<variant>/
  labels.parquet   key, species, cluster (Utf8): ONE label per training recording, the most
                   frequent call cluster among its embedded calls (ties: lowest id); recordings
                   without an embedded own-species call get the class "n" (one extra class per
                   species, so every recording keeps a fine target as in the window-level runs).
                   This is the ``fine_label_path`` input.
  events.parquet   key, species, begin, end, cluster (Utf8): one row per embedded call, the
                   ``fine_event_path`` input (time-local targets: a training crop is labelled
                   with the clusters of the calls inside it).
Variant name: call_<repr>_<kscheme>[_rand]
  repr     span (feature-map columns over the event) | crop (short crop around the event)
  kscheme  k4 k8 k16 (capped at n_calls // MIN_PER_CLUSTER) | sil (k in 2..16 maximising the
           cosine silhouette on <= 3000 calls)
  _rand    control with the same cluster sizes: events.parquet = within-species permutation
           of the call labels; labels.parquet = within-species permutation of the recordings'
           majority labels.
K-means (k-means++, n_init 4) on L2-normalised embeddings after removing the species mean
(as fineclusters_cluster.py).

Statistics (summary_calls.json): classes, cluster sizes, within-recording purity (share of a
recording's calls in its majority cluster, recordings with >= 3 calls; vs the random control),
NMI of the recording labels with the xeno-canto song/call tag (exactly 'song' vs exactly
'call', species with >= 5 of each; the window-level full_c0_k4 had 0.24) computed on the same
recordings for the window-level clusterings <cell>/full_c0_k{4,16} when present, call-level
NMI with the tag (every call inherits its recording's tag), and NMI between the call-level and
window-level recording labels.

Usage: python scripts/perch2/callclusters_cluster.py <cell> [<cell> ...]
Env: REPRS (span,crop), KSCHEMES (k4,k8,k16,sil), MIN_PER_CLUSTER (8), FC_ROOT.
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
from sklearn.metrics import normalized_mutual_info_score, silhouette_score

ROOT = Path(os.path.expanduser(os.environ.get("FC_ROOT", "~/esp-data-dev/perch2/fine_clusters")))
MIN_PER_CLUSTER = int(os.environ.get("MIN_PER_CLUSTER", "8"))
KSCHEMES = os.environ.get("KSCHEMES", "k4,k8,k16,sil").replace("+", ",").split(",")
REPRS = os.environ.get("REPRS", "span,crop").replace("+", ",").split(",")


def norm(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def choose_k(scheme: str, x: np.ndarray, seed: int) -> int:
    cap = max(1, len(x) // MIN_PER_CLUSTER)
    if scheme.startswith("k"):
        return max(1, min(int(scheme[1:]), cap))
    if scheme == "sil":
        rng = np.random.default_rng(seed)
        sub = x[rng.choice(len(x), min(len(x), 3000), replace=False)]
        best, best_k = -1.0, 1
        for k in range(2, min(16, cap, len(sub) // MIN_PER_CLUSTER) + 1):
            lab = KMeans(k, n_init=2, random_state=seed).fit_predict(sub)
            s = silhouette_score(sub, lab, metric="cosine")
            if s > best:
                best, best_k = s, k
        return best_k
    raise ValueError(scheme)


def majority(ev_row: np.ndarray, lab: np.ndarray, n_rows: int) -> np.ndarray:
    """Most frequent label per row (-1 for rows without events)."""
    out = np.full(n_rows, -1, dtype=np.int64)
    order = np.lexsort((lab, ev_row))
    r, lb = ev_row[order], lab[order]
    start = 0
    while start < len(r):
        end = start
        while end < len(r) and r[end] == r[start]:
            end += 1
        out[r[start]] = np.bincount(lb[start:end]).argmax()
        start = end
    return out


def tag_nmi(tags: list[str], lab: np.ndarray, species: list[str], rows: np.ndarray) -> tuple[float | None, int]:
    """Mean per-species NMI of labels with the exact song / call tag over ``rows``."""
    vals = []
    by_sp: dict[str, list[int]] = {}
    for i in rows:
        if tags[i] in ("song", "call") and lab[i] >= 0:
            by_sp.setdefault(species[i], []).append(i)
    for idx in by_sp.values():
        t = np.array([tags[i] for i in idx])
        if (t == "song").sum() >= 5 and (t == "call").sum() >= 5:
            vals.append(normalized_mutual_info_score(t, lab[idx]))
    return (float(np.mean(vals)), len(vals)) if vals else (None, 0)


def write(d: Path, name: str, df: pl.DataFrame) -> None:
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / f"{name}.{os.getpid()}.tmp"
    df.write_parquet(tmp)
    os.replace(tmp, d / name)  # atomic: runs may be reading


def run_cell(cell: str) -> None:
    src = ROOT / f"calls_{cell}"
    rows = pl.read_parquet(src / "rows.parquet")
    ev = pl.read_parquet(src / "events.parquet")
    n = len(rows)
    keys, species, tags = rows["key"].to_list(), rows["species"].to_list(), rows["calltype"].to_list()
    ev_row = ev["row"].to_numpy().astype(np.int64)
    ev_sp = ev["species"].to_list()
    out_dir = ROOT / cell
    summary: dict = {"_cell": {"rows": n, "rows_with_calls": int((rows["n_embedded"] > 0).sum()), "calls": len(ev)}}
    # window-level recording labels on the same rows, for comparison
    win = {}
    for wname in ("full_c0_k4", "full_c0_k16"):
        fp = out_dir / wname / "labels.parquet"
        if fp.exists():
            m = dict(zip(*pl.read_parquet(fp).select("key", "cluster").to_dict(as_series=False).values(), strict=True))
            win[wname] = np.array([int(m.get(k, -1)) for k in keys])
    sp_arr, ev_sp_arr = np.asarray(species), np.asarray(ev_sp)
    sp_ev: dict[str, np.ndarray] = {s: np.flatnonzero(ev_sp_arr == s) for s in sorted(set(ev_sp))}
    rows_with = np.flatnonzero(rows["n_embedded"].to_numpy() > 0)
    multi = np.flatnonzero(rows["n_embedded"].to_numpy() >= 3)
    for wname, wl in win.items():
        v, ns = tag_nmi(tags, wl, species, rows_with)
        summary[f"window_{wname}"] = {"nmi_songcall_rec": v, "nmi_species": ns}
    for rep in REPRS:
        emb = norm(np.load(src / f"emb_{rep}.npy").astype(np.float32))
        for scheme in KSCHEMES:
            t0 = time.time()
            name = f"call_{rep}_{scheme}"
            lab = np.full(len(ev), -1, dtype=np.int64)
            ks = []
            for si, (s, idx) in enumerate(sp_ev.items()):
                x = emb[idx]
                xc = norm(x - x.mean(0, keepdims=True))
                k = choose_k(scheme, xc, si)
                ks.append(k)
                lab[idx] = 0 if k <= 1 else KMeans(k, n_init=4, random_state=si).fit_predict(xc)
            rng = np.random.default_rng(0)
            rand = lab.copy()
            for idx in sp_ev.values():
                rand[idx] = rng.permutation(lab[idx])
            rec = majority(ev_row, lab, n)
            rec_rand = rec.copy()
            for s in sp_ev:
                r = np.flatnonzero((sp_arr == s) & (rec >= 0))
                rec_rand[r] = rng.permutation(rec[r])
            for variant, el, rl in ((name, lab, rec), (name + "_rand", rand, rec_rand)):
                d = out_dir / variant
                write(
                    d,
                    "labels.parquet",
                    pl.DataFrame(
                        {"key": keys, "species": species, "cluster": [str(c) if c >= 0 else "n" for c in rl.tolist()]},
                        schema={"key": pl.Utf8, "species": pl.Utf8, "cluster": pl.Utf8},
                    ),
                )
                write(
                    d,
                    "events.parquet",
                    ev.select("key", "species", "begin", "end").with_columns(
                        pl.Series("cluster", [str(c) for c in el.tolist()], dtype=pl.Utf8)
                    ),
                )
            # ---- statistics ----
            sizes = np.concatenate([np.bincount(lab[idx]) for idx in sp_ev.values()])
            pur, pur_r = [], []
            cnt = np.bincount(ev_row, minlength=n)
            for el, acc in ((lab, pur), (rand, pur_r)):
                order = np.argsort(ev_row, kind="stable")
                starts = np.concatenate([[0], np.cumsum(cnt)])
                for i in multi:
                    ll = el[order[starts[i] : starts[i + 1]]]
                    acc.append(np.bincount(ll).max() / len(ll))
            ev_tags = [tags[r] for r in ev_row]
            ev_nmi, ev_nmi_r = [], []
            for idx in sp_ev.values():
                t = np.array([ev_tags[i] for i in idx])
                m = (t == "song") | (t == "call")
                if (t == "song").sum() >= 20 and (t == "call").sum() >= 20:
                    ev_nmi.append(normalized_mutual_info_score(t[m], lab[idx][m]))
                    ev_nmi_r.append(normalized_mutual_info_score(t[m], rand[idx][m]))
            nmi_rec, ns = tag_nmi(tags, rec, species, rows_with)
            nmi_rec_r, _ = tag_nmi(tags, rec_rand, species, rows_with)
            st = {
                "classes": int(sum(ks)),
                "k_mean": float(np.mean(ks)),
                "k_hist": {str(k): int(c) for k, c in zip(*np.unique(ks, return_counts=True), strict=True)},
                "call_cluster_size_median": float(np.median(sizes)),
                "call_cluster_size_min": int(sizes.min()),
                "rec_purity": float(np.mean(pur)) if pur else None,
                "rec_purity_rand": float(np.mean(pur_r)) if pur_r else None,
                "rec_majority_share_of_classes": float(
                    np.mean([len(set(rec[(sp_arr == s) & (rec >= 0)])) / max(1, k) for s, k in zip(sp_ev, ks, strict=True)])
                ),
                "nmi_songcall_rec": nmi_rec,
                "nmi_songcall_rec_rand": nmi_rec_r,
                "nmi_songcall_species": ns,
                "nmi_songcall_call": float(np.mean(ev_nmi)) if ev_nmi else None,
                "nmi_songcall_call_rand": float(np.mean(ev_nmi_r)) if ev_nmi_r else None,
            }
            for wname, wl in win.items():
                vals = []
                for s in sp_ev:
                    r = np.flatnonzero((sp_arr == s) & (rec >= 0) & (wl >= 0))
                    if len(r) > 10:
                        vals.append(normalized_mutual_info_score(wl[r], rec[r]))
                st[f"nmi_vs_{wname}"] = float(np.mean(vals)) if vals else None
            summary[name] = st
            print(name, json.dumps(st), f"{time.time() - t0:.0f}s", flush=True)
    json.dump(summary, open(out_dir / "summary_calls.json", "w"), indent=1)
    print("WROTE", out_dir / "summary_calls.json", flush=True)


if __name__ == "__main__":
    for c in sys.argv[1:]:
        run_cell(c)
    print("ALL DONE", flush=True)
