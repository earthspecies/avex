# ruff: noqa: E501
"""Zero-shot soundscape evaluation of ESP's XenoMAE xc-classifier (frozen ViT-B/16 MAE + layerwise prototype head, 10,799 XC taxa).

Runs in the bioacoustic-ssl venv (jobs/perch2/xenomae_env.sh), NOT the avex venv: the model is their published
hf_model code loaded from the artifact that scripts/export_hf_model.py wrote (bit-exact gate at export), and the
front-end is their XenoMAEFeatureExtractor (peak-normalise, 5 s @ 32 kHz, 128 mel, 512 frames).
Same cached 5 s windows and the same metrics as scripts/perch2/eval_fastmode.py:
  pow      BirdSet POW-test_5s (eval_fastmode's "pow" part, POW_FILE eBird -> name map)
  dart     Dartmouth development sites (known species = species in XenoMAE's label space)
  birdset  HSN NBP NES PER POW SNE SSW UHH test_5s (<= 40,000 windows each), cmAP / AUROC / top-1 / top1_in_set
Label mapping: eBird code -> scientific name (eBird v2021, v2025, two synonyms, unique-epithet fallback, exactly as
eval_fastmode.ebird_code_index) -> XenoMAE output index via xc_classes.parquet canonical_name.
Every metric is also reported on the classes the baseline run maps ("_on_baseline_classes"), for a matched comparison.
A parity check first compares the published model with the in-repo LayerwiseProtoClassifier on real POW windows.

Usage: python eval_xenomae_soundscapes.py <artifact dir> <head ckpt> [baseline run dir]
Env: PARTS (default pow,dart,birdset), BIRDSET_SETS, XENOMAE_BS (default 64), OUT (json path).
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

REPO = Path(os.path.expanduser("~/xenomae_src/bioacoustic-ssl"))
sys.path.insert(0, str(REPO))
from hf_model import XenoMAEFeatureExtractor, XenoMAEForAudioClassification  # noqa: E402

ART, HEAD_CKPT = Path(sys.argv[1]), Path(sys.argv[2])
BASE_RUN = Path(sys.argv[3]) if len(sys.argv) > 3 else None
AVEX = Path(os.path.expanduser("~/avex"))
CFG_DIR = AVEX / "configs/data_configs/perch2"
CACHE = Path(os.path.expanduser("~/esp-data-dev/perch2/eval_cache"))
OUT = Path(os.environ.get("OUT", os.path.expanduser("~/esp-data-dev/perch2/xenomae/xenomae_zeroshot_eval.json")))
LOGIT_DIR = OUT.parent / "zeroshot_logits"
LOGIT_DIR.mkdir(parents=True, exist_ok=True)
PARTS = os.environ.get("PARTS", "pow,dart,birdset").split(",")
BIRDSET_SETS = os.environ.get("BIRDSET_SETS", "HSN,NBP,NES,PER,POW,SNE,SSW,UHH").split(",")
BS = int(os.environ.get("XENOMAE_BS", "64"))
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# fp32 throughout (the model card: bf16 autocast wrecks these features); no TF32 either.
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK") or 8))

model = XenoMAEForAudioClassification.from_pretrained(ART).eval()
fe = XenoMAEFeatureExtractor.from_pretrained(ART)
classes = pd.read_parquet(ART / "xc_classes.parquet").sort_values("label_index")
assert list(classes.label_index) == list(range(len(classes))) == list(range(model.config.num_labels))
NAMES = list(classes.canonical_name)
NAME_IDX = {n: i for i, n in enumerate(NAMES)}
# Output units the head never saw audio for (the 11,737-class pre-rebuild head: 946 such units).
DEAD = set(np.flatnonzero(~classes.has_train_audio.to_numpy(bool)).tolist()) if "has_train_audio" in classes else set()
print("units without training audio:", len(DEAD), flush=True)
print(f"model {ART} | {len(NAMES)} classes | device {dev} | layer weights (softmax):",
      np.round(torch.softmax(model.layer_weights.detach(), 0).numpy(), 3).tolist(), flush=True)


def spectrogram(windows_int16: np.ndarray) -> torch.Tensor:
    wav = torch.from_numpy(np.ascontiguousarray(windows_int16).astype(np.float32) / 32767.0)
    return fe(wav, sampling_rate=32000, return_tensors="pt")["input_values"]


# ------------------------------------------------------------- parity vs the in-repo model on real audio
def parity_check() -> dict:
    state = torch.load(HEAD_CKPT, map_location="cpu", mmap=True, weights_only=True)["model"]
    if "encoder.cls_token" in state:  # current training layout (LayerwiseProtoClassifier)
        from bioacoustic_ssl.models import LayerwiseProtoClassifier, ViTBackbone
        from hf_model.conversion import RELEASE_HEAD, reference_encoder_kwargs

        ref = LayerwiseProtoClassifier(
            ViTBackbone(**reference_encoder_kwargs()), num_classes=len(NAMES), mixer="block_diagonal",
            layer_norm=True, **RELEASE_HEAD,
        )
    else:  # the Aug-2026 flat ViTProtoLayerwise layout the backup's head was trained with (code at 6c3c6fd)
        sys.path.insert(0, os.path.expanduser("~/xenomae_src/bioacoustic-ssl-6c3c6fd/src"))
        from soundscape_ssl.hf.conversion import RELEASE_HEAD as RH
        from soundscape_ssl.hf.conversion import reference_encoder_kwargs as rek
        from soundscape_ssl.models import ViTProtoLayerwise

        ref = ViTProtoLayerwise(num_classes=len(NAMES), mixer="block_diagonal", layer_norm=True, **RH, **rek())
    ref.load_state_dict(state, strict=True)
    ref.eval()
    win = np.load(CACHE / "pow_test5s_32000_160000.npy", mmap_mode="r")
    x = spectrogram(win[100:104])
    model.cpu()
    with torch.no_grad():
        a = ref(x)
        b = model(x).logits
    model.to(dev)
    res = {"inputs": "4 real POW windows (CPU, fp32)", "bit_exact": bool(torch.equal(a, b)),
           "max_abs_diff": float((a - b).abs().max())}
    print("PARITY published vs in-repo LayerwiseProtoClassifier:", res, flush=True)
    del ref, state
    return res


model.to(dev)


@torch.no_grad()
def logits_of(windows: np.ndarray) -> np.ndarray:
    out = np.zeros((len(windows), len(NAMES)), dtype=np.float32)
    t0 = time.time()
    for s in range(0, len(windows), BS):
        x = spectrogram(windows[s : s + BS]).to(dev)
        out[s : s + len(x)] = model(x).logits.float().cpu().numpy()
        if (s // BS) % 200 == 0:
            print(f"    {s + len(x)}/{len(windows)} windows {time.time() - t0:.0f}s", flush=True)
    return out


def species_metrics(logits: np.ndarray, y: np.ndarray) -> dict:
    """As eval_fastmode.species_metrics (multilabel, BCE head: F1 thresholds sigmoid at 0.5)."""
    pos = y.sum(0)
    ap_cls = [c for c in range(y.shape[1]) if pos[c] > 0]
    auc_cls = [c for c in ap_cls if pos[c] < len(y)]
    cmap = float(np.mean([average_precision_score(y[:, c], logits[:, c]) for c in ap_cls]))
    auroc = float(np.mean([roc_auc_score(y[:, c], logits[:, c]) for c in auc_cls]))
    labelled = y.sum(1) > 0
    top = logits.argmax(1)
    top1 = float(y[labelled, top[labelled]].mean())
    prob = 1.0 / (1.0 + np.exp(-logits[:, ap_cls]))
    f1 = float(f1_score(y[:, ap_cls], prob >= 0.5, average="macro", zero_division=0))
    cols = np.flatnonzero(pos > 0)
    t1s = float(y[labelled][:, cols][np.arange(int(labelled.sum())), logits[labelled][:, cols].argmax(1)].mean())
    return {"cmAP": cmap, "AUROC": auroc, "top1": top1, "top1_in_set": t1s, "F1": f1, "n_classes_scored": len(ap_cls)}


def multihot(labels: list, index: dict[str, int]) -> tuple[np.ndarray, np.ndarray]:
    y = np.zeros((len(labels), len(NAMES)), dtype=np.float32)
    ok = np.zeros(len(labels), dtype=bool)
    for i, labs in enumerate(labels):
        if labs is None:
            continue
        ok[i] = True
        for lab in labs:
            if lab in index:
                y[i, index[lab]] = 1.0
    return y, ok


T21 = json.load(open(AVEX / "avex/data/ebird_taxonomy_v2021.json"))
T25 = json.load(open(AVEX / "avex/data/ebird_taxonomy_v2025.json"))
SYN = {"Corthylio calendula": "Regulus calendula", "Dryobates villosus": "Leuconotopicus villosus"}


def ebird_index(codes: set[str], names: dict[str, int]) -> tuple[dict[str, int], dict[str, str]]:
    """eval_fastmode.ebird_code_index against an arbitrary name -> column map."""
    by_ep: dict[str, list[str]] = {}
    for n in names:
        p = n.split()
        if len(p) == 2:
            by_ep.setdefault(p[1], []).append(n)
    index, how = {}, {}
    for c in sorted(codes):
        cands = [x for x in ((t.get(c) or {}).get("sci_name") for t in (T21, T25)) if x]
        cands += [SYN[x] for x in cands if x in SYN]
        hit = next((x for x in cands if x in names), None)
        if hit is None and cands:
            same = by_ep.get(cands[0].split()[-1], [])
            if len(same) == 1:
                hit, how[c] = same[0], f"epithet match: {cands[0]} -> {same[0]}"
        if hit is not None:
            index[c] = names[hit]
    return index, how


BASE_SPECIES: set[str] | None = None
if BASE_RUN is not None:
    BASE_SPECIES = set(json.load(open(BASE_RUN / "multihead_label_maps.json"))["species"])
    print(f"baseline {BASE_RUN}: {len(BASE_SPECIES)} species", flush=True)


def score(tag: str, logits: np.ndarray, y: np.ndarray, base_cols: list[int] | None) -> dict:
    res = {"n": int(len(y)), "n_labelled": int((y.sum(1) > 0).sum()), "xc": species_metrics(logits, y)}
    if base_cols is not None:
        # Matched classes: labels outside the baseline's mapped classes removed (those windows become
        # negatives / unlabelled exactly as they are for the baseline), predictions unchanged.
        keep = np.zeros(y.shape[1], dtype=bool)
        keep[base_cols] = True
        yb = y * keep
        res["xc_on_baseline_classes"] = species_metrics(logits, yb)
    m = res["xc"]
    print(f"  {tag:8s} n={res['n']} lab={res['n_labelled']} cmAP={m['cmAP']:.4f} AUROC={m['AUROC']:.4f} top1={m['top1']:.4f} "
          f"top1_in_set={m['top1_in_set']:.4f} F1={m['F1']:.4f} classes={m['n_classes_scored']}"
          + (f" | on baseline classes cmAP={res['xc_on_baseline_classes']['cmAP']:.4f} AUROC={res['xc_on_baseline_classes']['AUROC']:.4f} "
             f"top1_in_set={res['xc_on_baseline_classes']['top1_in_set']:.4f} classes={res['xc_on_baseline_classes']['n_classes_scored']}"
             if "xc_on_baseline_classes" in res else ""), flush=True)
    return res


results: dict = json.load(open(OUT)) if OUT.exists() else {}
results.update({"artifact": str(ART), "head_ckpt": str(HEAD_CKPT), "baseline_run": str(BASE_RUN), "n_classes": len(NAMES)})
if "parity" in PARTS or "parity" not in results:
    results["parity"] = parity_check()


def save_logits(tag: str, logits: np.ndarray, cols: list[int] | None = None) -> None:
    np.save(LOGIT_DIR / f"{tag}.npy", (logits if cols is None else logits[:, cols]).astype(np.float16))


if "pow" in PARTS:
    pf = json.load(open(CFG_DIR / "fastmode_pow_species.json"))
    win = np.load(CACHE / "pow_test5s_32000_160000.npy", mmap_mode="r")
    codes = json.load(open(CACHE / "pow_test5s_32000_160000.json"))
    idx = {c: NAME_IDX[n] for c, n in pf["ebird_to_canonical"].items() if n in NAME_IDX}
    y, ok = multihot(codes, idx)
    lg = logits_of(win)
    save_logits("pow", lg)
    base_cols = [NAME_IDX[n] for c, n in pf["ebird_to_canonical"].items() if n in NAME_IDX and BASE_SPECIES and n in BASE_SPECIES] if BASE_SPECIES else None
    results["pow"] = score("pow", lg[ok], y[ok], base_cols)
    results["pow"]["unmapped_codes"] = sorted({c for labs in codes if labs for c in labs if c not in idx})
    json.dump(results, open(OUT, "w"), indent=1)

if "dart" in PARTS:
    win = np.load(CACHE / "dartmouth_dev_32000_160000.npy", mmap_mode="r")
    labels = json.load(open(CACHE / "dartmouth_dev_32000_160000.json"))
    y, ok = multihot(labels, NAME_IDX)
    lg = logits_of(win)
    save_logits("dartmouth_dev", lg)
    all_sp = {s for labs in labels if labs for s in labs}
    base_cols = [NAME_IDX[s] for s in all_sp if s in NAME_IDX and s in BASE_SPECIES] if BASE_SPECIES else None
    results["dart"] = score("dart", lg[ok], y[ok], base_cols)
    results["dart"]["species_outside_xc"] = sorted(s for s in all_sp if s not in NAME_IDX)
    json.dump(results, open(OUT, "w"), indent=1)

if "birdset" in PARTS:
    results.setdefault("birdset", {})
    for name in BIRDSET_SETS:
        t0 = time.time()
        tag = f"birdset_{name.lower()}_test5s_max40000_32000_160000"
        win = np.load(CACHE / f"{tag}.npy", mmap_mode="r")
        codes = json.load(open(CACHE / f"{tag}.json"))
        all_codes = {c for labs in codes if labs for c in labs}
        idx, how = ebird_index(all_codes, NAME_IDX)
        y, ok = multihot(codes, idx)
        base_cols = None
        if BASE_SPECIES:
            bidx, _ = ebird_index(all_codes, {s: i for i, s in enumerate(sorted(BASE_SPECIES))})
            base_cols = sorted({idx[c] for c in bidx if c in idx})
        lg = logits_of(win)
        cols = sorted(set(idx.values()))
        save_logits(f"birdset_{name.lower()}", lg, cols)
        res = score(name, lg[ok], y[ok], base_cols)
        res.update({"codes": len(all_codes), "unmapped_codes": sorted(all_codes - set(idx)), "fuzzy_mapped": how,
                    "mapped_to_units_without_training_audio": sorted(c for c, j in idx.items() if j in DEAD),
                    "saved_columns": cols, "seconds": round(time.time() - t0)})
        results["birdset"][name] = res
        json.dump(results, open(OUT, "w"), indent=1)
    for key in ("xc", "xc_on_baseline_classes"):
        for label, sets in (("7 (no POW)", [s for s in results["birdset"] if s != "POW"]), ("8", list(results["birdset"]))):
            v = [results["birdset"][s][key] for s in sets if key in results["birdset"][s]]
            if v:
                mean = {m: float(np.mean([x[m] for x in v])) for m in ("cmAP", "AUROC", "top1", "top1_in_set")}
                results.setdefault("birdset_mean", {}).setdefault(key, {})[label] = mean
                print(f"BIRDSET MEAN {label} [{key}] " + " ".join(f"{k}={x:.4f}" for k, x in mean.items()), flush=True)
json.dump(results, open(OUT, "w"), indent=1)
print("wrote", OUT)
