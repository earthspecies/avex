# ruff: noqa: B007, B023, DOC201, E501
"""Evaluate a multi-head checkpoint in the fast-feedback environment.

Parts (EVAL_PARTS, comma-separated; default all):
  val      the run's held-out validation recordings (weak, single-label)
  pow      BirdSet POW-test_5s soundscape segments (multi-label, includes empty segments)
  heldout  100 bird species the model never trained on (10 focal clips each): embeddings only
  otters   Giant Otters call types: embeddings only (retrieval ROC-AUC is the number to watch)
  dart     Dartmouth Avian Soundscapes, development sites: known-species prediction and
           unseen-species embeddings   (dart_holdout = the held-back sites, on request only)
  a2o      A2O annotated soundscapes, Eastern Australia (Zenodo 23108062), 5 s windows; on request
           only (EVAL_PARTS=a2o; manifest from scripts/perch2/a2o/build_a2o_manifest.py)

Species prediction (val / pow / dart), for the linear and the prototype head:
  cmAP (class-mean average precision), macro AUROC, top-1 accuracy, macro F1
(BirdSet protocol on soundscapes: every 5 s segment is scored, empty segments count as negatives
for every class; top-1 is over segments with at least one label. Scores are raw logits; F1 uses
the arg-max class on ``val``; on soundscapes it thresholds at 0.5 the sigmoid probability for
BCE-trained heads and the softmax probability for softmax-trained ones.)
Embeddings: retrieval ROC-AUC / P@1 and K-means clustering NMI / ARI (single-label items).

The fixed evaluation windows (pow, heldout, otters, dart) are cached once as int16 arrays under
~/esp-data-dev/perch2/eval_cache and memory-mapped afterwards, so they cost seconds per run.
A run given only extra parts (no val / pow) merges them into its existing result file.

Usage: python scripts/perch2/eval_fastmode.py <run_dir> [checkpoint_name]
"""

from __future__ import annotations

import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
import yaml
from alp_data.dataset import DatasetConfig, dataset_from_config
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from avex.configs import RunConfig
from avex.data.dataset import batch_to_torch, build_dataloaders
from avex.evaluation.clustering import eval_clustering
from avex.evaluation.retrieval import eval_retrieval
from avex.models.get_model import get_model

CFG_DIR = "configs/data_configs/perch2"
CACHE_DIR = os.path.expanduser(os.environ.get("AVEX_EVAL_CACHE", "~/esp-data-dev/perch2/eval_cache"))
ALL_PARTS = {"val", "pow", "heldout", "otters", "dart", "repertoire", "bzunseen"}
EXTRA_PARTS = {"heldout", "otters", "dart", "dart_holdout", "repertoire", "bzunseen"}
PARTS = set(os.environ.get("EVAL_PARTS", ",".join(sorted(ALL_PARTS))).split(","))
HELDOUT_SPECIES, HELDOUT_PER_SPECIES = 100, 10

run_dir = Path(sys.argv[1])
if not (run_dir / "config.yml").exists():  # allow passing the parent: take the latest run
    run_dir = sorted(p for p in run_dir.iterdir() if (p / "config.yml").exists())[-1]
ckpt_name = sys.argv[2] if len(sys.argv) > 2 else "final_model.pt"
print("run:", run_dir, "| checkpoint:", ckpt_name, "| parts:", sorted(PARTS))

raw_cfg = yaml.safe_load(open(run_dir / "config.yml"))
raw_cfg["model_spec"]["device"] = "cuda"  # saved as e.g. "cuda:0", which the schema rejects
raw_cfg["model_spec"]["audio_config"].setdefault("extra_config", {})
raw_cfg["model_spec"]["audio_config"]["extra_config"]["val_drop_last"] = False  # score every clip
raw_cfg["model_spec"]["audio_config"]["extra_config"]["train_repeats"] = None
raw_cfg["num_workers"] = 0  # the val set is small; threads fetch it (no spawned workers in a script)
cfg = RunConfig.model_validate(raw_cfg)
mh = (cfg.model_spec.extra_config or {}).get("multihead", {})
mh["compile_backbone"] = False
SPECIES_LOSS = mh.get("species_loss", "softmax")
species_map: dict[str, int] = json.load(open(run_dir / "multihead_label_maps.json"))["species"]
n_species = len(species_map)
dev = torch.device("cuda")
cfg.model_spec.device = "cuda"
model = get_model(cfg.model_spec, num_classes=n_species).to(dev)
state = torch.load(run_dir / ckpt_name, map_location="cpu", weights_only=False)
state = state.get("model_state_dict", state)
missing = model.load_state_dict({k.removeprefix("module."): v for k, v in state.items()}, strict=False)
print("checkpoint loaded; missing:", len(missing.missing_keys), "unexpected:", len(missing.unexpected_keys))
model.eval()
SR = cfg.model_spec.audio_config.sample_rate
WIN = cfg.model_spec.audio_config.target_length_seconds * SR
POW_FILE = json.load(open(f"{CFG_DIR}/fastmode_pow_species.json"))

out_path = run_dir / f"fastmode_eval_{Path(ckpt_name).stem}.json"
results: dict[str, dict] = {"run": str(run_dir), "checkpoint": ckpt_name, "n_species": n_species}
if out_path.exists() and not ({"val", "pow"} <= PARTS):
    results.update(json.load(open(out_path)))


# ------------------------------------------------------------------ helpers
@torch.no_grad()
def forward(wav: torch.Tensor) -> dict[str, np.ndarray]:
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(wav.to(dev))
    return {k: out[k].float().cpu().numpy() for k in ("embedding", "species", "proto") if k in out}


def embed(windows: np.ndarray, bs: int = 256) -> dict[str, np.ndarray]:
    """Run the model over an (N, WIN) int16 array."""
    outs: dict[str, list] = {}
    for s in range(0, len(windows), bs):
        wav = torch.from_numpy(np.ascontiguousarray(windows[s : s + bs])).float() / 32767.0
        for k, v in forward(wav).items():
            outs.setdefault(k, []).append(v)
    return {k: np.concatenate(v) for k, v in outs.items()}


def fit_window(wav: torch.Tensor, centre: bool) -> torch.Tensor:
    if wav.dim() == 2:
        wav = wav.mean(0)
    if wav.numel() > WIN:
        start = (wav.numel() - WIN) // 2 if centre else 0
        wav = wav[start : start + WIN]
    return F.pad(wav, (0, max(0, WIN - wav.numel())))


def cached_windows(name: str, n: int, load_one, cache_dir: str | None = None) -> tuple[np.ndarray, list]:  # noqa: ANN001
    """Fixed evaluation windows as an int16 memmap plus per-window labels (None = unreadable).

    ``load_one(i)`` returns ``(float waveform tensor of length WIN, labels)`` and is only called
    the first time; afterwards the arrays are read from the cache directory.
    """
    cache_dir = cache_dir or CACHE_DIR
    wav_fp = os.path.join(cache_dir, f"{name}_{SR}_{WIN}.npy")
    lab_fp = os.path.join(cache_dir, f"{name}_{SR}_{WIN}.json")
    if os.path.exists(wav_fp) and os.path.exists(lab_fp):
        return np.load(wav_fp, mmap_mode="r"), json.load(open(lab_fp))
    t0 = time.time()

    def safe(i: int):  # noqa: ANN202
        try:
            wav, labels = load_one(i)
            return (wav.clamp(-1, 1) * 32767.0).round().to(torch.int16).numpy(), labels
        except Exception as exc:  # noqa: BLE001
            print(f"{name}: window {i} unreadable:", repr(exc)[:120])
            return np.zeros(WIN, dtype=np.int16), None

    with ThreadPoolExecutor(16) as ex:
        items = list(ex.map(safe, range(n)))
    arr = np.stack([w for w, _ in items])
    labels = [lab for _, lab in items]
    os.makedirs(cache_dir, exist_ok=True)
    tmp = f"{wav_fp}.{os.getpid()}.tmp.npy"
    np.save(tmp, arr)
    os.replace(tmp, wav_fp)
    with open(f"{lab_fp}.{os.getpid()}.tmp", "w") as fh:
        json.dump(labels, fh)
    os.replace(f"{lab_fp}.{os.getpid()}.tmp", lab_fp)
    print(f"{name}: cached {n} windows ({arr.nbytes / 1e6:.0f} MB) in {time.time() - t0:.0f}s -> {wav_fp}")
    return arr, labels


def multihot(labels: list, index: dict[str, int], width: int) -> tuple[np.ndarray, np.ndarray]:
    """Targets (N, width) for label lists, and a mask of readable windows."""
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


def species_metrics(logits: np.ndarray, y: np.ndarray, multilabel: bool) -> dict[str, float]:
    """y: (N, C) multi-hot. Returns cmAP, AUROC, top-1 and macro F1."""
    pos = y.sum(0)
    ap_cls = [c for c in range(y.shape[1]) if pos[c] > 0]
    auc_cls = [c for c in ap_cls if pos[c] < len(y)]
    cmap = float(np.mean([average_precision_score(y[:, c], logits[:, c]) for c in ap_cls]))
    auroc = float(np.mean([roc_auc_score(y[:, c], logits[:, c]) for c in auc_cls]))
    labelled = y.sum(1) > 0
    top = logits.argmax(1)
    top1 = float(y[labelled, top[labelled]].mean())
    if multilabel:
        t = torch.from_numpy(logits)
        prob = (torch.sigmoid(t) if SPECIES_LOSS == "bce" else torch.softmax(t, dim=1)).numpy()
        f1 = float(f1_score(y[:, ap_cls], (prob >= 0.5)[:, ap_cls], average="macro", zero_division=0))
    else:
        f1 = float(f1_score(y.argmax(1), top, labels=ap_cls, average="macro", zero_division=0))
    return {"cmAP": cmap, "AUROC": auroc, "top1": top1, "F1": f1, "n_classes_scored": len(ap_cls)}


def embedding_metrics(emb: np.ndarray, y: np.ndarray) -> dict[str, float]:
    labelled = y.sum(1) > 0
    e, yl = torch.from_numpy(emb[labelled]), torch.from_numpy(y[labelled])
    res = dict(eval_retrieval(e, yl.float()))
    single = y.sum(1) == 1
    res.update(eval_clustering(torch.from_numpy(emb[single]), torch.from_numpy(y[single].argmax(1))))
    keys = ("retrieval_roc_auc", "retrieval_precision_at_1", "clustering_nmi", "clustering_ari")
    return {k: float(v) for k, v in res.items() if k in keys}


def frame_of(ds) -> pl.DataFrame:  # noqa: ANN001
    df = ds._data._df
    if isinstance(df, pl.LazyFrame):
        df = df.collect()
    return df if isinstance(df, pl.DataFrame) else pl.from_pandas(df)


def print_species(tag: str, res: dict) -> None:
    for head in ("species", "proto"):
        if head in res:
            m = res[head]
            print(
                f"  {tag:3s} {head:7s} cmAP={m['cmAP']:.4f} AUROC={m['AUROC']:.4f} top1={m['top1']:.4f} "
                f"F1={m['F1']:.4f} (classes scored: {m['n_classes_scored']})"
            )


def print_embed(tag: str, e: dict, extra: str = "") -> None:
    print(
        f"  {tag:3s} embed   retrieval ROC-AUC={e['retrieval_roc_auc']:.4f} P@1={e['retrieval_precision_at_1']:.4f} | "
        f"clustering NMI={e['clustering_nmi']:.4f} ARI={e['clustering_ari']:.4f}{extra}"
    )


# ------------------------------------------------------------------ parts
def part_val() -> None:
    t0 = time.time()
    torch.manual_seed(0)
    _, val_dl, _ = build_dataloaders(cfg, device="cuda")
    # Large species sets have very large validation sets (16k clips, 1,536 classes): score every
    # clip of the POW species plus a fixed random sample of the rest, at most VAL_MAX clips.
    val_max = int(os.environ.get("EVAL_VAL_MAX", 4000))
    if len(val_dl.dataset) > val_max:
        names = frame_of(val_dl.dataset.ds)["canonical_name"].to_list()
        pow_set = set(POW_FILE["species"])
        keep = [i for i, s in enumerate(names) if s in pow_set]
        rest = [i for i, s in enumerate(names) if s not in pow_set]
        random.Random(0).shuffle(rest)
        val_dl.dataset.index_subset = sorted(keep + rest[: max(0, val_max - len(keep))])
        print(f"val: scoring {len(val_dl.dataset)} of {len(names)} clips (all {len(keep)} POW-species clips kept)")
    outs: dict[str, list] = {}
    ys = []
    for b in val_dl:
        b = batch_to_torch(b)
        ys.append(
            (F.one_hot(b["mh_species"].clamp_min(0), n_species).float() * (b["mh_species"] >= 0).unsqueeze(1)).numpy()
        )
        for k, v in forward(b["raw_wav"]).items():
            outs.setdefault(k, []).append(v)
    out = {k: np.concatenate(v) for k, v in outs.items()}
    y = np.concatenate(ys)
    print(f"val: {len(y)} clips, {int((y.sum(0) > 0).sum())} species present ({time.time() - t0:.0f}s)")
    # Comparable across models trained on different species sets: restricted to the POW species.
    cols = [species_map[s] for s in POW_FILE["species"] if s in species_map]
    rows = y[:, cols].sum(1) > 0 if cols else np.zeros(len(y), dtype=bool)
    # Embedding metrics on the POW-species clips when the label space is large (K-means with
    # >1,000 clusters on the full set took most of an hour).
    emb_rows = rows if (n_species > 100 and rows.any()) else np.ones(len(y), dtype=bool)
    res = {
        "n": int(len(y)),
        "embedding": embedding_metrics(
            out["embedding"][emb_rows], y[emb_rows][:, cols] if n_species > 100 and rows.any() else y
        ),
    }
    for head in ("species", "proto"):
        if head in out:
            res[head] = species_metrics(out[head], y, multilabel=False)
    if rows.any() and "species" in out:
        res["species_pow"] = species_metrics(out["species"][rows][:, cols], y[rows][:, cols], multilabel=False)
        res["species_pow"]["n"] = int(rows.sum())
    results["val"] = res
    print_species("val", res)
    print_embed("val", res["embedding"])


def part_pow() -> None:
    t0 = time.time()
    holder: dict = {}

    def pow_ds():  # noqa: ANN202
        if "ds" not in holder:
            holder["ds"], _ = dataset_from_config(
                DatasetConfig(dataset_name="birdset", split="POW-test_5s", sample_rate=SR)
            )
        return holder["ds"]

    def load_one(i: int):  # noqa: ANN202
        item = pow_ds()[i]
        codes = item.get("ebird_code_multilabel") or []
        codes = json.loads(codes) if isinstance(codes, str) else list(codes)
        return fit_window(torch.as_tensor(np.asarray(item["audio"], dtype=np.float32)), centre=False), codes

    cached = os.path.exists(os.path.join(CACHE_DIR, f"pow_test5s_{SR}_{WIN}.npy"))
    windows, codes = cached_windows("pow_test5s", 0 if cached else len(pow_ds()), load_one)
    code_index = {c: species_map[name] for c, name in POW_FILE["ebird_to_canonical"].items() if name in species_map}
    unmapped = sorted({c for labs in codes if labs for c in labs if c not in code_index})
    y, ok = multihot(codes, code_index, n_species)
    out = embed(windows)
    out = {k: v[ok] for k, v in out.items()}
    y = y[ok]
    print(
        f"pow: {len(y)} segments, {int((y.sum(1) > 0).sum())} labelled, {int((y.sum(0) > 0).sum())} species present; "
        f"codes outside the label space: {unmapped} ({time.time() - t0:.0f}s)"
    )
    res = {
        "n": int(len(y)),
        "n_labelled": int((y.sum(1) > 0).sum()),
        "unmapped_codes": unmapped,
        "embedding": embedding_metrics(out["embedding"], y),
    }
    for head in ("species", "proto"):
        if head in out:
            res[head] = species_metrics(out[head], y, multilabel=True)
    results["pow"] = res
    print_species("pow", res)
    print_embed("pow", res["embedding"])


BIRDSET_SETS = os.environ.get("BIRDSET_SETS", "HSN,NBP,NES,PER,POW,SNE,SSW,UHH").split(",")
BIRDSET_MAX = int(os.environ.get("BIRDSET_MAX", "40000"))  # windows are held in RAM (320 kB each)


def ebird_code_index(codes: set[str]) -> tuple[dict[str, int], dict[str, str]]:
    """eBird code -> class index: v2021 scientific name, known synonyms, v2025 name, unique epithet."""
    from avex.data.ebird_taxonomy import load as load_ebird

    synonyms = {"Corthylio calendula": "Regulus calendula", "Dryobates villosus": "Leuconotopicus villosus",
                "Drepanis coccinea": "Vestiaria coccinea"}  # iiwi (UHH): eBird 2021 name vs our label map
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


def part_birdset() -> None:
    """Zero-shot species prediction on the BirdSet soundscape test sets (5 s segments, incl. empty ones)."""
    results.setdefault("birdset", {})
    for name in BIRDSET_SETS:
        t0 = time.time()
        holder: dict = {}

        def ds_():  # noqa: ANN202
            if "ds" not in holder:
                holder["ds"], _ = dataset_from_config(
                    DatasetConfig(dataset_name="birdset", split=f"{name}-test_5s", sample_rate=SR)
                )  # noqa: B023
                n_all = len(holder["ds"])
                rng = np.random.default_rng(0)
                holder["pick"] = (
                    np.sort(rng.choice(n_all, BIRDSET_MAX, replace=False)) if n_all > BIRDSET_MAX else np.arange(n_all)
                )
                holder["n_all"] = n_all
            return holder["ds"]

        def load_one(i: int):  # noqa: ANN202
            item = ds_()[int(holder["pick"][i])]  # noqa: B023
            codes = item.get("ebird_code_multilabel") or []
            codes = json.loads(codes) if isinstance(codes, str) else list(codes)
            return fit_window(torch.as_tensor(np.asarray(item["audio"], dtype=np.float32)), centre=False), codes

        tag = f"birdset_{name.lower()}_test5s_max{BIRDSET_MAX}"
        cached = os.path.exists(os.path.join(CACHE_DIR, f"{tag}_{SR}_{WIN}.npy"))
        if not cached:
            ds_()
        windows, codes = cached_windows(tag, 0 if cached else len(holder["pick"]), load_one)
        all_codes = {c for labs in codes if labs for c in labs}
        code_index, how = ebird_code_index(all_codes)
        unmapped = sorted(all_codes - set(code_index))
        y, ok = multihot(codes, code_index, n_species)
        out = embed(windows)
        out = {k: v[ok] for k, v in out.items()}
        y = y[ok]
        res = {
            "n": int(len(y)),
            "n_total": holder.get("n_all"),
            "n_labelled": int((y.sum(1) > 0).sum()),
            "codes": len(all_codes),
            "unmapped_codes": unmapped,
            "fuzzy_mapped": how,
        }
        for head in ("species", "proto"):
            if head in out:
                res[head] = species_metrics(out[head], y, multilabel=True)
                # BirdSet protocol: predictions restricted to the test set's own classes.
                cols = np.flatnonzero(y.sum(0) > 0)
                lab = y.sum(1) > 0
                res[head]["top1_in_set"] = float(
                    y[lab][:, cols][np.arange(int(lab.sum())), out[head][lab][:, cols].argmax(1)].mean()
                )
        results["birdset"][name] = res
        print(
            f"birdset {name}: {len(y)} segments, {res['n_labelled']} labelled, {len(all_codes)} codes, "
            f"unmapped {unmapped}, fuzzy {how} ({time.time() - t0:.0f}s)"
        )
        print_species(name, res)
        json.dump(results, open(out_path, "w"), indent=1)
    for head in ("species", "proto"):
        vals = [r[head] for r in results["birdset"].values() if head in r]
        if vals:
            print(
                f"  BIRDSET MEAN ({len(vals)} sets) {head:7s} cmAP={np.mean([v['cmAP'] for v in vals]):.4f} "
                f"AUROC={np.mean([v['AUROC'] for v in vals]):.4f} top1={np.mean([v['top1'] for v in vals]):.4f} "
                f"top1_in_set={np.mean([v['top1_in_set'] for v in vals]):.4f} | per set top1_in_set: "
                + " ".join(f"{k}={r[head]['top1_in_set']:.3f}" for k, r in results["birdset"].items() if head in r)
            )


REP_ROOT = os.path.expanduser(os.environ.get("REPERTOIRE_VAL", "~/esp-data-dev/perch2/repertoire_val"))
REP_CAP = int(os.environ.get("REPERTOIRE_CAP", "300"))  # clips per call type (fixed random subset)


def group_retrieval(emb: np.ndarray, labels: list[str], groups: list[str]) -> dict[str, float]:
    """Call-type retrieval that never matches a query with clips of its own group (individual / session).

    Returns the mean per-query ROC-AUC (same call type vs other, over other-group clips) and the
    class-balanced precision@1.
    """
    e = torch.from_numpy(emb).float()
    e = torch.nn.functional.normalize(e, dim=1)
    sim = (e @ e.T).numpy()
    lab = np.array(labels)
    grp = np.array(groups)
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


def part_repertoire() -> None:
    """Call-type (repertoire) validation sets: ~/esp-data-dev/perch2/repertoire_val/<dataset>/manifest.csv.

    Validation only (kept separate from the AVEX suite tasks, which are evaluation). Clips are centred in a
    zero-padded window; call types need >= 10 clips in >= 2 groups; at most REP_CAP clips per type.
    """
    import csv

    import soundfile as sf

    results["repertoire"] = {}
    for ds_dir in sorted(Path(REP_ROOT).iterdir()) if os.path.isdir(REP_ROOT) else []:
        man = ds_dir / "manifest.csv"
        if not man.exists():
            continue
        rows = list(csv.DictReader(open(man)))
        if rows and "in_benchmark" in rows[0]:
            rows = [r for r in rows if str(r["in_benchmark"]).lower() in ("1", "true", "yes")]
        by_type: dict[str, list[dict]] = {}
        for r in rows:
            by_type.setdefault(r["call_type"], []).append(r)
        rng = random.Random(0)
        keep: list[dict] = []
        for t, rs in sorted(by_type.items()):
            if len(rs) < 10 or len({r["group"] for r in rs}) < 2:
                continue
            rs = sorted(rs, key=lambda r: r["clip_id"])
            keep += rng.sample(rs, REP_CAP) if len(rs) > REP_CAP else rs
        if len({r["call_type"] for r in keep}) < 2:
            continue

        def load_one(i: int, keep=keep, ds_dir=ds_dir):  # noqa: ANN001, ANN202
            wav, sr = sf.read(str(ds_dir / keep[i]["path"]), dtype="float32", always_2d=True)
            assert sr == SR, sr
            return fit_window(torch.from_numpy(wav.mean(1)), centre=True), [keep[i]["call_type"], keep[i]["group"]]

        tag = f"rep_{ds_dir.name}_cap{REP_CAP}"
        cached = os.path.exists(os.path.join(CACHE_DIR, f"{tag}_{SR}_{WIN}.npy"))
        windows, labels = cached_windows(tag, 0 if cached else len(keep), load_one)
        ok = [i for i, lab in enumerate(labels) if lab]
        out = embed(windows)
        # centre-padded clips: also move short clips to the centre of the window (fit_window pads at the end)
        res = group_retrieval(out["embedding"][ok], [labels[i][0] for i in ok], [labels[i][1] for i in ok])
        res["n"] = len(ok)
        results["repertoire"][ds_dir.name] = res
        print(
            f"  rep {ds_dir.name:18s} n={len(ok)} types={res['n_types']} retrieval ROC-AUC={res['retrieval_roc_auc']:.4f} "
            f"balanced P@1={res['p_at_1_balanced']:.4f}"
        )
    if results["repertoire"]:
        vals = list(results["repertoire"].values())
        results["repertoire_mean"] = {
            "retrieval_roc_auc": float(np.mean([v["retrieval_roc_auc"] for v in vals])),
            "p_at_1_balanced": float(np.mean([v["p_at_1_balanced"] for v in vals])),
            "n_sets": len(vals),
        }
        print(
            f"  REPERTOIRE MEAN ({len(vals)} sets) ROC-AUC={results['repertoire_mean']['retrieval_roc_auc']:.4f} "
            f"balanced P@1={results['repertoire_mean']['p_at_1_balanced']:.4f}"
        )


BZ_K, BZ_M, BZ_DRAWS = 10, 5, 200  # matched task size: classes x clips per class, random draws


def matched_retrieval(emb: np.ndarray, labels: list[str], rng: np.random.Generator) -> dict[str, float]:
    """Retrieval at a FIXED task size (BZ_K classes x BZ_M clips), averaged over random draws, so that sets
    with different numbers of species are comparable. Returns None-like {} if there are too few classes."""
    lab = np.array(labels)
    classes = [c for c in sorted(set(labels)) if (lab == c).sum() >= BZ_M]
    if len(classes) < BZ_K:
        return {"n_classes_ge_m": len(classes)}
    e = torch.nn.functional.normalize(torch.from_numpy(emb).float(), dim=1).numpy()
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


def part_bzunseen() -> None:
    """BEANS-Zero unseen taxa, grouped by how far each held-out species is from THIS run's training label space:
    new_species (genus trained on), new_genus (family trained on), new_family. Labels the run trained on are
    excluded. Embedding retrieval at a matched task size; birds-only variant where enough classes exist."""
    lab_info = json.load(open(f"{CFG_DIR}/beans_zero_unseen_labels.json"))
    tax = json.load(open(f"{CFG_DIR}/train_taxonomy.json"))
    trained = set(species_map)
    genera = {tax[s]["genus"] if s in tax else s.split()[0] for s in trained}
    families = {tax[s]["family"] for s in trained if s in tax and tax[s].get("family")}
    holder: dict = {}

    def rows() -> list:
        if "rows" not in holder:
            out = []
            for level in ("species", "genus", "family"):
                ds, _ = dataset_from_config(
                    DatasetConfig(dataset_name="beans_zero", split=f"unseen-{level}-sci", sample_rate=SR)
                )
                df = ds._data
                df = df._df if hasattr(df, "_df") else df
                labs = [
                    str(v) for v in (df["output"].to_list() if hasattr(df["output"], "to_list") else list(df["output"]))
                ]
                out += [(ds, i, lab) for i, lab in enumerate(labs)]
            holder["rows"] = out
        return holder["rows"]

    def load_one(i: int):  # noqa: ANN202
        ds, j, lab = rows()[i]
        return fit_window(torch.as_tensor(np.asarray(ds[j]["audio"], dtype=np.float32)), centre=True), [lab]

    cached = os.path.exists(os.path.join(CACHE_DIR, f"beans_zero_unseen_{SR}_{WIN}.npy"))
    windows, labels = cached_windows("beans_zero_unseen", 0 if cached else len(rows()), load_one)
    emb = embed(windows)["embedding"]
    groups: dict[str, list[int]] = {"new_species": [], "new_genus": [], "new_family": []}
    n_seen = 0
    for i, lab in enumerate(labels):
        if not lab or lab[0] not in lab_info:
            continue
        info = lab_info[lab[0]]
        names = {lab[0], info.get("canonical")} - {None}
        if names & trained:
            n_seen += 1
            continue
        genus = info.get("genus") or lab[0].split()[0]
        level = (
            "new_species"
            if (genus in genera or lab[0].split()[0] in genera)
            else ("new_genus" if info.get("family") in families else "new_family")
        )
        groups[level].append(i)
    res: dict = {"n_clips_trained_on_excluded": n_seen, "task": f"{BZ_K} classes x {BZ_M} clips, {BZ_DRAWS} draws"}
    for level, idx in groups.items():
        labs = [labels[i][0] for i in idx]
        birds = [k for k, i in enumerate(idx) if lab_info[labels[i][0]].get("class") == "Aves"]
        r = {
            "n": len(idx),
            "n_species": len(set(labs)),
            "all": matched_retrieval(emb[idx], labs, np.random.default_rng(0)),
            "birds": matched_retrieval(emb[idx][birds], [labs[k] for k in birds], np.random.default_rng(0)),
            "n_bird_species": len({labs[k] for k in birds}),
        }
        res[level] = r
        a, b = r["all"], r["birds"]
        print(
            f"  bz  {level:11s} n={len(idx)} species={r['n_species']} (>={BZ_M} clips: {a.get('n_classes_ge_m')}) "
            + (
                f"ROC-AUC={a['retrieval_roc_auc']:.4f}+-{a['roc_auc_sd']:.3f} P@1={a['p_at_1']:.4f}"
                if "p_at_1" in a
                else "too few classes"
            )
            + (
                f" | birds ROC-AUC={b['retrieval_roc_auc']:.4f} P@1={b['p_at_1']:.4f} ({b['n_classes_ge_m']} classes)"
                if "p_at_1" in b
                else " | birds: too few"
            )
        )
    # Fixed set for comparing MODELS: every held-out label the run did not train on, birds only (the distance
    # groups above change membership from run to run, so they compare distances within a run, not runs).
    idx = [i for g in groups.values() for i in g if lab_info[labels[i][0]].get("class") == "Aves"]
    res["all_birds"] = {
        "n": len(idx),
        "n_species": len({labels[i][0] for i in idx}),
        "all": matched_retrieval(emb[idx], [labels[i][0] for i in idx], np.random.default_rng(0)),
    }
    if "p_at_1" in res["all_birds"]["all"]:
        a = res["all_birds"]["all"]
        print(
            f"  bz  all_birds   n={len(idx)} species={res['all_birds']['n_species']} ROC-AUC={a['retrieval_roc_auc']:.4f} P@1={a['p_at_1']:.4f}"
        )
    results["bz_unseen"] = res


def heldout_clips() -> list[tuple[object, int, str]]:
    by_species: dict[str, list[tuple[object, int]]] = {}
    for name, split in (("xeno-canto", "validation"), ("inaturalist", "val")):
        ds, _ = dataset_from_config(DatasetConfig(dataset_name=name, split=split, version="0.2.0", sample_rate=SR))
        df = frame_of(ds)
        keep = pl.col("canonical_name").is_not_null()
        if "class" in df.columns:
            keep = keep & (pl.col("class") == "Aves")
        if "32khz_path" in df.columns:
            keep = keep & pl.col("32khz_path").is_not_null() & (pl.col("32khz_path") != "")
        for row, sp in df.with_row_index("_row").filter(keep).select(["_row", "canonical_name"]).iter_rows():
            by_species.setdefault(sp, []).append((ds, int(row)))
    reserved = json.load(open(f"{CFG_DIR}/fastmode_heldout_species.json"))["species"]
    return [(ds, row, sp) for sp in reserved for ds, row in by_species.get(sp, [])[:HELDOUT_PER_SPECIES]]


def part_heldout() -> None:
    """100 reserved bird species (never in any training set), 10 focal clips each, centre crops."""
    t0 = time.time()
    holder: dict = {}

    def load_one(i: int):  # noqa: ANN202
        ds, row, sp = holder["clips"][i]
        return fit_window(torch.as_tensor(np.asarray(ds[row]["audio"], dtype=np.float32)), centre=True), [sp]

    wav_fp = os.path.join(CACHE_DIR, f"heldout_species_{SR}_{WIN}.npy")
    if os.path.exists(wav_fp):
        n = HELDOUT_SPECIES * HELDOUT_PER_SPECIES  # unused when cached
    else:
        holder["clips"] = heldout_clips()
        n = len(holder["clips"])
    windows, labels = cached_windows("heldout_species", n, load_one)
    names = sorted({lab[0] for lab in labels if lab})
    trained_on = [s for s in names if s in species_map]
    index = {s: i for i, s in enumerate(names) if s not in species_map}  # only truly unseen species
    y, ok = multihot(labels, index, len(names))
    ok &= y.sum(1) > 0
    out = embed(windows)
    res = {
        "n": int(ok.sum()),
        "n_species": len(index),
        "excluded_trained_species": len(trained_on),
        "embedding": embedding_metrics(out["embedding"][ok], y[ok]),
    }
    results["heldout"] = res
    print(f"heldout: {res['n']} clips of {res['n_species']} unseen bird species ({time.time() - t0:.0f}s)")
    print_embed("ho", res["embedding"])


def part_otters() -> None:
    """Giant Otters call types (benchmark task giant_otters_vocalization), centre crops / padding."""
    t0 = time.time()
    holder: dict = {}

    def get() -> tuple:
        if "ds" not in holder:
            holder["ds"], _ = dataset_from_config(
                DatasetConfig(dataset_name="giant_otters", split="test", sample_rate=SR)
            )
            holder["labels"] = [None if v is None else str(v) for v in frame_of(holder["ds"])["vocalization"].to_list()]
        return holder["ds"], holder["labels"]

    def load_one(i: int):  # noqa: ANN202
        ds, labs = get()
        return fit_window(torch.as_tensor(np.asarray(ds[i]["audio"], dtype=np.float32)), centre=True), (
            [labs[i]] if labs[i] else []
        )

    wav_fp = os.path.join(CACHE_DIR, f"giant_otters_{SR}_{WIN}.npy")
    n = 0 if os.path.exists(wav_fp) else len(get()[1])
    windows, labels = cached_windows("giant_otters", n, load_one)
    types = sorted({lab[0] for lab in labels if lab})
    y, ok = multihot(labels, {t: i for i, t in enumerate(types)}, len(types))
    ok &= y.sum(1) > 0
    out = embed(windows)
    res = {"n": int(ok.sum()), "n_types": len(types), "embedding": embedding_metrics(out["embedding"][ok], y[ok])}
    results["otters"] = res
    print(f"otters: {res['n']} clips, {len(types)} vocalization types ({time.time() - t0:.0f}s)")
    print_embed("ott", res["embedding"])


def read_gcs_window(url: str, start_s: float, seconds: float) -> torch.Tensor:
    """Exact window of a 16-bit PCM WAV (local mirror if present, else two GCS range requests)."""
    import urllib.parse

    import requests

    from avex.data import segment_reader as sr_mod

    local = sr_mod.local_mirror_path(url)
    if local is not None:
        with open(local, "rb") as fh:
            rate, channels, width, off, _ = sr_mod._parse_wav_header(fh.read(8192))
            block = channels * width
            fh.seek(off + int(start_s * rate) * block)
            raw = fh.read(int(seconds * rate) * block)
    else:
        bucket, _, blob = url[len("gs://") :].partition("/")
        http = f"https://storage.googleapis.com/{bucket}/{urllib.parse.quote(blob, safe='/')}"
        auth = {"Authorization": f"Bearer {sr_mod._token()}"}
        head = requests.get(http, headers={**auth, "Range": "bytes=0-8191"}, timeout=120)
        head.raise_for_status()
        rate, channels, width, off, _ = sr_mod._parse_wav_header(head.content)
        block = channels * width
        lo = off + int(start_s * rate) * block
        body = requests.get(
            http, headers={**auth, "Range": f"bytes={lo}-{lo + int(seconds * rate) * block - 1}"}, timeout=120
        )
        body.raise_for_status()
        raw = body.content
    wav = np.frombuffer(raw[: len(raw) - len(raw) % block], dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        wav = wav.reshape(-1, channels).mean(1)
    return fit_window(torch.from_numpy(wav.copy()), centre=False)


def part_dart(subset: str = "dev") -> None:
    """Dartmouth soundscapes: known species -> prediction; unseen species -> embedding retrieval."""
    t0 = time.time()
    manifest = json.load(open(f"{CFG_DIR}/dartmouth_eval_manifest.json"))
    segs = [s for s in manifest["segments"] if s["subset"] == subset]

    def load_one(i: int):  # noqa: ANN202
        return read_gcs_window(segs[i]["path"], segs[i]["start"], manifest["window_seconds"]), segs[i]["labels"]

    windows, labels = cached_windows(f"dartmouth_{subset}", len(segs), load_one)
    unseen = [sp for sp in manifest["species"] if sp not in species_map]
    y_known, ok = multihot(labels, species_map, n_species)
    y_unseen, _ = multihot(labels, {sp: i for i, sp in enumerate(unseen)}, max(1, len(unseen)))
    out = embed(windows)
    out = {k: v[ok] for k, v in out.items()}
    y_known, y_unseen = y_known[ok], y_unseen[ok]
    key = "dart" if subset == "dev" else f"dart_{subset}"
    res = {
        "n": int(ok.sum()),
        "n_known_species": int((y_known.sum(0) > 0).sum()),
        "n_unseen_species": int((y_unseen.sum(0) > 0).sum()),
    }
    if (y_known.sum(0) > 0).any():
        for head in ("species", "proto"):
            if head in out:
                res[head] = species_metrics(out[head], y_known, multilabel=True)
        # Comparable across species sets: only the POW species' classes.
        cols = [
            species_map[s] for s in POW_FILE["species"] if s in species_map and y_known[:, species_map[s]].sum() > 0
        ]
        if cols and "species" in out:
            res["species_pow"] = species_metrics(out["species"][:, cols], y_known[:, cols], multilabel=True)
    # unseen species: windows whose ONLY label is one unseen species, species with >= 5 such windows
    single = (y_unseen.sum(1) == 1) & (y_known.sum(1) == 0)
    if single.any():
        keep_cls = np.flatnonzero(y_unseen[single].sum(0) >= 5)
        rows = single & (y_unseen[:, keep_cls].sum(1) == 1)
        if len(keep_cls) >= 2 and rows.sum() >= 20:
            res["unseen_embedding"] = embedding_metrics(out["embedding"][rows], y_unseen[rows][:, keep_cls])
            res["unseen_embedding"]["n"] = int(rows.sum())
            res["unseen_embedding"]["n_species"] = int(len(keep_cls))
    results[key] = res
    print(
        f"{key}: {res['n']} windows, {res['n_known_species']} known / {res['n_unseen_species']} unseen species ({time.time() - t0:.0f}s)"
    )
    print_species("da", res)
    if "unseen_embedding" in res:
        e = res["unseen_embedding"]
        print(
            f"  da  unseen  retrieval ROC-AUC={e['retrieval_roc_auc']:.4f} P@1={e['retrieval_precision_at_1']:.4f} | "
            f"clustering NMI={e['clustering_nmi']:.4f} (n={e['n']}, species={e['n_species']})"
        )


# A2O windows are rebuilt from GCS in ~15 s, so they are cached on node-local scratch (no audio on NFS).
A2O_CACHE = os.environ.get("A2O_CACHE") or (
    f"/scratch/{os.environ.get('USER', 'user')}/a2o_eval_cache" if os.path.isdir("/scratch") else CACHE_DIR
)
A2O_MANIFEST = os.path.expanduser(
    os.environ.get("A2O_MANIFEST", "~/esp-data-dev/perch2/eval_data/a2o_doohan/a2o_eval_manifest.json")
)


# Spelling variants / older lumps in our label maps (used by part_a2o only; BirdSet mapping unchanged).
# Trichoglossus moluccanus (Rainbow Lorikeet) was part of T. haematodus before the split.
A2O_SYNONYMS = {
    "Trichoglossus moluccanus": "Trichoglossus haematodus",
    "Corcorax melanorhamphos": "Corcorax melanoramphos",
    "Artamus leucorynchus": "Artamus leucorhynchos",
    "Stizoptera bichenovii": "Taeniopygia bichenovii",
    "Cacomantis pallidus": "Heteroscenes pallidus",
    "Neophema bourkii": "Neopsephotus bourkii",
    "Taeniopygia guttata": "Taeniopygia castanotis",
}


def part_a2o() -> None:
    """A2O annotated soundscapes (Doohan et al., Zenodo 23108062): BirdSet-style 5 s windows, every
    window scored (empty ones are negatives). Off by default (EVAL_PARTS=a2o). One scoring per label
    set in the manifest (e.g. ``expert``, and others if present). eBird codes are mapped to our label
    map through ``ebird_code_index`` and, failing that, through the dataset's IOC scientific name."""
    t0 = time.time()
    man = json.load(open(A2O_MANIFEST))
    wins, seconds = man["windows"], float(man["window_seconds"])
    files = sorted({w["file"] for w in wins})
    tag = f"a2o_{man.get('version', 'v1')}_{len(wins)}w"
    cached = os.path.exists(os.path.join(A2O_CACHE, f"{tag}_{SR}_{WIN}.npy"))
    store: dict[str, torch.Tensor] = {}
    if not cached:  # read every recording once (FLAC on GCS), then slice the windows
        from alp_data.io import anypath, audio_stereo_to_mono, read_audio

        def read_file(rel: str) -> None:
            audio, rate = read_audio(anypath(man["audio_root"]) / rel)
            audio = audio_stereo_to_mono(audio, mono_method="average").astype(np.float32)
            if rate != SR:
                import librosa

                audio = librosa.resample(audio, orig_sr=rate, target_sr=SR)
            store[rel] = torch.from_numpy(audio)

        with ThreadPoolExecutor(16) as ex:
            list(ex.map(read_file, files))

    def load_one(i: int):  # noqa: ANN202
        w = wins[i]
        a = store[w["file"]]
        s = int(round(w["start"] * SR))
        return fit_window(a[s : s + int(seconds * SR)], centre=False), w["labels"]

    windows, labels = cached_windows(tag, 0 if cached else len(wins), load_one, cache_dir=A2O_CACHE)
    store.clear()
    out = embed(windows)
    ok = np.array([lab is not None for lab in labels])
    out = {k: v[ok] for k, v in out.items()}
    labels = [lab for lab in labels if lab is not None]
    sci_of = {c: s.get("sci_ioc") for c, s in man["species"].items()}
    res_all: dict = {"n_windows": int(ok.sum()), "n_files": len(files), "window_seconds": seconds}
    for lset in man["label_sets"]:
        codes = [lab.get(lset, []) for lab in labels]
        all_codes = {c for labs in codes for c in labs}
        code_index, how = ebird_code_index(all_codes)
        for c in sorted(all_codes - set(code_index)):  # fall back to the IOC name, then A2O synonyms
            name = sci_of.get(c)
            if name in species_map:
                code_index[c], how[c] = species_map[name], f"IOC name: {name}"
            elif A2O_SYNONYMS.get(name) in species_map:
                code_index[c], how[c] = species_map[A2O_SYNONYMS[name]], f"synonym: {name} -> {A2O_SYNONYMS[name]}"
        unmapped = sorted(all_codes - set(code_index))
        n_ev = {c: sum(c in labs for labs in codes) for c in all_codes}
        y, _ = multihot(codes, code_index, n_species)
        res = {
            "n": int(len(y)),
            "n_labelled_any": int(sum(bool(labs) for labs in codes)),
            "n_labelled_mapped": int((y.sum(1) > 0).sum()),
            "codes": len(all_codes),
            "codes_mapped": len(code_index),
            "unmapped_codes": {c: n_ev[c] for c in unmapped},
            "unmapped_window_labels": int(sum(n_ev[c] for c in unmapped)),
            "mapped_window_labels": int(sum(n_ev[c] for c in code_index)),
            "fuzzy_mapped": {c: v for c, v in how.items()},
        }
        for head in ("species", "proto"):
            if head in out and (y.sum(0) > 0).any():
                res[head] = species_metrics(out[head], y, multilabel=True)
                cols = np.flatnonzero(y.sum(0) > 0)
                lab = y.sum(1) > 0
                res[head]["top1_in_set"] = float(
                    y[lab][:, cols][np.arange(int(lab.sum())), out[head][lab][:, cols].argmax(1)].mean()
                )
                # per eBird code (for comparisons on the classes two label maps share)
                res[head]["ap_per_code"] = {
                    c: float(average_precision_score(y[:, k], out[head][:, k]))
                    for c, k in code_index.items()
                    if y[:, k].sum() > 0
                }
                res[head]["auroc_per_code"] = {
                    c: float(roc_auc_score(y[:, k], out[head][:, k]))
                    for c, k in code_index.items()
                    if 0 < y[:, k].sum() < len(y)
                }
        res_all[lset] = res
        print(
            f"a2o [{lset}]: {res['n']} windows, {res['n_labelled_mapped']}/{res['n_labelled_any']} labelled (mapped/any), "
            f"{res['codes_mapped']}/{res['codes']} codes mapped, unmapped window-labels "
            f"{res['unmapped_window_labels']} vs mapped {res['mapped_window_labels']}"
        )
        print_species("a2o", res)
        for head in ("species", "proto"):
            if head in res:
                print(f"  a2o {head:7s} top1_in_set={res[head]['top1_in_set']:.4f}")
    results["a2o"] = res_all
    print(f"a2o done ({time.time() - t0:.0f}s)")


# ------------------------------------------------------------------ run
random.seed(0)
RUNNERS = [
    ("val", part_val),
    ("pow", part_pow),
    ("heldout", part_heldout),
    ("otters", part_otters),
    ("dart", part_dart),
    ("dart_holdout", lambda: part_dart("holdout")),
    ("birdset", part_birdset),
    ("repertoire", part_repertoire),
    ("bzunseen", part_bzunseen),
    ("a2o", part_a2o),  # off by default: EVAL_PARTS=a2o
]
t_all = time.time()
failed = []
for part, fn in RUNNERS:
    if part not in PARTS:
        continue
    try:
        fn()
    except Exception as exc:  # noqa: BLE001
        failed.append(part)
        print(f"{part.upper()} EVALUATION FAILED:", repr(exc)[:300])
        if part in ("val", "pow"):  # the core parts must not fail silently
            raise
json.dump(results, open(out_path, "w"), indent=1)
print(f"\nFASTMODE RESULTS {run_dir.parent.name} ({time.time() - t_all:.0f}s; failed parts: {failed or 'none'})")
print("wrote", out_path)
