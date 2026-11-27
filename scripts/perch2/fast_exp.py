#!/usr/bin/env python3
"""Fast-feedback experiment tool (POW species environment). Pure config work: no code edits.

make <name> [--base pseudo_bce|baseline_bce|pseudo|baseline] [--data-base audioset] key=value ...
    Write configs/run_configs/perch2/fast/<name>.yml from a base config plus overrides.
    * `a.b.c=value`      dotted path into the run config (value parsed as YAML), e.g.
          training_params.lr=0.0003   seed=1
          model_spec.extra_config.multihead.dropout=0.2
          model_spec.extra_config.multihead.loss_weights.source=0
          model_spec.extra_config.multihead.mixup.n=0
          model_spec.audio_config.extra_config.train_target_length_choices=[5]
    * `data.key=value`   option of the `multihead_targets` data transform (a per-experiment
          data config is written), e.g. data.pseudolabel_min_score=0.6  data.max_per_species=1000
    * `--data-base audioset` adds a small class-balanced AudioSet subset to the training data.
    * `--noise` mixes the 32 kHz background-noise pool into training items (9 dirs, p=0.4, SNR -5..20 dB;
          tune with model_spec.audio_config.extra_config.noise_prob=<p> / .noise_snr_db=[lo, hi] /
          .noise_max_files=<N> (random subset of the pool) / .nocall_prob=<p>).
    * `--noise-only a,b` uses only the named pool folders (e.g. wham_noise,audioset_v1).
collect [name ...]
    Table of finished experiments (all if no names) from runs/perch2/fast/*/.
"""

from __future__ import annotations

import copy
import glob
import json
import os
import sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RUN_CFG = "configs/run_configs/perch2"
DATA_CFG = "configs/data_configs/perch2"


# 32 kHz background-noise pool: the 9 directories of the NatureLM-tiny main run
# (train_config_tiny_stage2_plus_v16_typed.yaml), applied to 40% of samples as there; `--noise`
# switches it on with noise_prob=0.4 and noise_snr_db=[-5, 20] (override with ...extra_config.noise_prob=...).
NOISE_PREFIX = "model_spec.audio_config.extra_config"
NOISE_CACHE = "/home/david_earthspecies_org/esp-data-dev/perch2/noise_pool_32k_9dirs.json"
NOISE_DIRS = (
    "["
    + ", ".join(
        f"gs://foundation-model-data/audio_32k/noise/{d}"
        for d in (
            "idmt_v1",
            "tut2016_10s_v1",
            "urbansound_v1",
            "orcasound_shipnoise_10s",
            "deepship_10s",
            "shipsear_10s",
            "wham_noise",
            "audioset_v1",
            "silentcities_sampled_big_filtered_cropped_32kHz_v1_plus_avex_v1",
        )
    )
    + "]"
)


class _Dumper(yaml.SafeDumper):
    """Indent list items under their key (the repository's yamllint style)."""

    def increase_indent(self, flow: bool = False, indentless: bool = False) -> None:  # noqa: ARG002
        return super().increase_indent(flow, False)


def set_path(d: dict, dotted: str, value) -> None:  # noqa: ANN001
    keys = dotted.split(".")
    for k in keys[:-1]:
        if not isinstance(d.get(k), dict):
            d[k] = {}
        d = d[k]
    d[keys[-1]] = value


def make(argv: list[str]) -> None:
    name, base, data_base, overrides = argv[0], "pseudo_bce", None, []
    it = iter(argv[1:])
    for a in it:
        if a == "--base":
            base = next(it)
        elif a == "--data-base":
            data_base = next(it)
        elif a == "--species-set":
            # pow12 | pow24 | pow48 | birds96 | birds192 | birds384 | birds768 | birds1536
            # (configs/data_configs/perch2/species_sets/, built by fastmode_species_sets.py)
            overrides.append(f"data.species_allowlist_path={DATA_CFG}/species_sets/{next(it)}.json")
        elif a == "--cap":
            overrides.append(f"data.max_per_species={next(it)}")
        elif a == "--noise-only":
            # comma-separated subset of the pool's folder names (diversity experiments)
            names = next(it).split(",")
            dirs = "[" + ", ".join(f"gs://foundation-model-data/audio_32k/noise/{d}" for d in names) + "]"
            tag = "_".join(sorted(n[:6] for n in names))
            overrides = [
                f"{NOISE_PREFIX}.noise_dirs={dirs}",
                f"{NOISE_PREFIX}.noise_list_cache={NOISE_CACHE.replace('9dirs', tag)}",
                f"{NOISE_PREFIX}.noise_prob=0.4",
            ] + overrides
        elif a == "--noise":
            overrides = [
                f"{NOISE_PREFIX}.noise_dirs={NOISE_DIRS}",
                f"{NOISE_PREFIX}.noise_list_cache={NOISE_CACHE}",
                f"{NOISE_PREFIX}.noise_prob=0.4",
            ] + overrides
        else:
            overrides.append(a)
    cfg = yaml.safe_load(open(f"{ROOT}/{RUN_CFG}/fastmode_pow_{base}.yml"))
    cfg = copy.deepcopy(cfg)
    data_over = {}
    for ov in overrides:
        key, _, raw = ov.partition("=")
        val = yaml.safe_load(raw)
        if key.startswith("data."):
            data_over[key[5:]] = val
        else:
            set_path(cfg, key, val)
    data_path = cfg["dataset_config"]
    if data_base:
        data_path = f"{DATA_CFG}/data_fastmode_pow_pseudo_{data_base}.yml"
    if data_over:
        dcfg = yaml.safe_load(open(f"{ROOT}/{data_path}"))
        t = next(t for t in dcfg["transformations"] if t["type"] == "multihead_targets")
        # `data.longtail_upsample=[threshold, max_repeats]` appends alp-data's designated
        # `long_tail_upsample` transform after the targets are built (train only: avex drops it
        # for val/test), instead of setting an option of multihead_targets.
        lt = data_over.pop("longtail_upsample", None)
        t.update(data_over)
        if lt:
            dcfg["transformations"].append(
                {
                    "type": "long_tail_upsample",
                    "property": t.get("species_feature", "canonical_name"),
                    "sufficient_threshold": int(lt[0]),
                    "max_repeats": int(lt[1]),
                }
            )
        data_path = f"{DATA_CFG}/fast/{name}.yml"
        yaml.dump(dcfg, open(f"{ROOT}/{data_path}", "w"), Dumper=_Dumper, sort_keys=False)
    cfg["dataset_config"] = data_path
    cfg["output_dir"] = f"./runs/perch2/fast/{name}"
    cfg["run_name"] = f"fast_{name}"
    out = f"{RUN_CFG}/fast/{name}.yml"
    # In-training validation cost ~11% of a run (3 x ~70 s at 96 species) and is not used: eval_fastmode.py
    # scores the final model. Keep it with training_params.skip_validation=false.
    if not any(a.startswith("training_params.skip_validation=") for a in argv):
        cfg.setdefault("training_params", {})["skip_validation"] = True
    yaml.dump(cfg, open(f"{ROOT}/{out}", "w"), Dumper=_Dumper, sort_keys=False)
    os.makedirs(f"{ROOT}/runs/perch2/fast/{name}", exist_ok=True)
    json.dump(
        {"name": name, "base": base, "data_base": data_base, "overrides": overrides},
        open(f"{ROOT}/runs/perch2/fast/{name}/experiment.json", "w"),
        indent=1,
    )
    print(out)


def collect(names: list[str]) -> None:
    rows = []
    for d in sorted(glob.glob(f"{ROOT}/runs/perch2/fast/*/")):
        name = os.path.basename(d.rstrip("/"))
        if names and name not in names:
            continue
        evals = sorted(glob.glob(f"{d}*/fastmode_eval_{os.environ.get('FAST_CKPT', 'final_model')}.json"))
        meta = json.load(open(f"{d}experiment.json")) if os.path.exists(f"{d}experiment.json") else {}
        if not evals:
            rows.append((name, None, meta))
            continue
        rows.append((name, json.load(open(evals[-1])), meta))
    hdr = (
        "name",
        "score",
        "val_cmAP",
        "pow_cmAP",
        "val_top1",
        "pow_top1",
        "pow_AUROC",
        "pow_F1",
        "pow_cmAP_proto",
        "val_retr",
        "pow_retr",
        "val_NMI",
        "ho_retr",
        "ho_P@1",
        "ho_NMI",
        "otter_retr",
        "val_cmAP_powsp",
        "dart_cmAP",
        "dart_top1",
        "dart_unseen_retr",
        "score3",
    )
    print(" | ".join(hdr) + " | overrides")
    for name, r, meta in rows:
        ov = (
            " ".join(meta.get("overrides", []))
            + (f" [base={meta.get('base')}]" if meta.get("base") not in (None, "pseudo_bce") else "")
            + (f" [data={meta['data_base']}]" if meta.get("data_base") else "")
        )
        if r is None:
            print(f"{name} | (no result yet) | {ov}")
            continue
        v, p = r["val"], r["pow"]
        score = (v["species"]["cmAP"] + p["species"]["cmAP"]) / 2
        vals = [
            score,
            v["species"]["cmAP"],
            p["species"]["cmAP"],
            v["species"]["top1"],
            p["species"]["top1"],
            p["species"]["AUROC"],
            p["species"]["F1"],
            p.get("proto", {}).get("cmAP", float("nan")),
            v["embedding"]["retrieval_roc_auc"],
            p["embedding"]["retrieval_roc_auc"],
            v["embedding"]["clustering_nmi"],
        ]
        # held-out SPECIES (100 unseen bird species): embedding metrics only; nan until back-filled
        ho = (r.get("heldout") or {}).get("embedding", {})
        vals += [
            ho.get("retrieval_roc_auc", float("nan")),
            ho.get("retrieval_precision_at_1", float("nan")),
            ho.get("clustering_nmi", float("nan")),
        ]
        # Giant Otters call types: retrieval ROC-AUC over the vocalization label
        vals.append(((r.get("otters") or {}).get("embedding") or {}).get("retrieval_roc_auc", float("nan")))
        # held-out focal cmAP restricted to the POW species (comparable across species sets)
        vals.append((v.get("species_pow") or {}).get("cmAP", float("nan")))
        # Dartmouth soundscapes (dev sites): known-species prediction and unseen-species retrieval.
        # score3 = mean(val cmAP, POW cmAP, Dartmouth cmAP): the selection score once Dartmouth is
        # available, so settings are not chosen on POW alone.
        da = r.get("dart") or {}
        da_cmap = (da.get("species") or {}).get("cmAP", float("nan"))
        vals += [
            da_cmap,
            (da.get("species") or {}).get("top1", float("nan")),
            (da.get("unseen_embedding") or {}).get("retrieval_roc_auc", float("nan")),
            (v["species"]["cmAP"] + p["species"]["cmAP"] + da_cmap) / 3,
        ]
        print(f"{name} | " + " | ".join(f"{x:.4f}" for x in vals) + f" | {ov}")


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("make", "collect"):
        sys.exit(__doc__)
    (make if sys.argv[1] == "make" else collect)(sys.argv[2:])
