# AVEX eval gotchas & fixes (bioacoustic retrieval/clustering/probe suite)

Notes from evaluating NatureLM-audio 32 kHz BEATs checkpoints on the benchmark
(BEANS, BirdSet, vocal repertoire, individual-ID). Several are **general bugs in `main`**
that any eval hits; others are dataset/methodology specifics. File refs are approximate.

## 1. CRITICAL — checkpoint loading in `run_evaluate.py` silently loads random weights
`run_evaluate.py` (main, ~line 470-483) loads an experiment `checkpoint_path` with a naive
`base_model.load_state_dict(state, strict=False)`. It does **not** reconcile the wrapper's
`backbone.` prefix. A **flat/bare state_dict** (e.g. NatureLM `audio_encoder/beats.pt`, whose
keys are `post_extract_proj.*`, not `backbone.post_extract_proj.*`) matches **0 keys → the
backbone stays randomly initialized**, and main logs nothing to reveal it.
- **Symptom:** near-chance retrieval (ROC-AUC ~0.5, P@1 ~random) despite "Loaded checkpoint from …".
- **Fix:** route through the prefix-aware `avex.models.utils.load._load_checkpoint`
  (adds/removes `backbone.`, strips `model.`/classifier, logs "X/Y params matched"). `load_model()`
  already uses it — which is why a standalone `load_model` parity test passes while the eval is wrong.
- **How to detect on main:** check the loaded weights aren't random (compare a tensor to the ckpt,
  or confirm 0 missing/unexpected). If it prints "X/Y params matched", the fix is present.

## 2. torch >= 2.11 compat in the streaming embedding extractor
`embedding_utils.py`: `(None,) + embedding_dim` where `embedding_dim` is a `torch.Size` raises
`TypeError: torch.Size() takes an iterable of 'int' (item 0 is 'NoneType')` on torch 2.11
(older torch returned a plain tuple). Also affects `label_shape` for multi-label.
- **Bites:** only the **streaming** path (`probe_storage_aggregation: none` / footprint > memory
  limit). The in-memory (mean-storage) path already coerces via `tuple()`, so retrieval-with-mean is fine.
- **Fix:** coerce shapes to plain tuples at source (`embedding_dims = [tuple(...)]`, `label_shape = tuple(...)`).

## 3. Pooling: masked vs unmasked
`extract_embeddings(aggregation="mean")` did a plain `torch.mean` over ALL frames incl. padding.
`forward()` uses masked mean (`beats_model.py:267-275`). Fixed `extract_embeddings` to stash
`_last_frame_padding` in `forward` and apply masked mean/max (excludes padded frames). Only matters
when inputs are padded (short clips); no-op for full-length (e.g. CBI clips are exactly 10 s).

## 4. Multi-label datasets stored as JSON strings (BirdSet)
`labels_from_features` expects real lists; BirdSet `ebird_code_multilabel` is a JSON **string**
(`'["amecro"]'`, `'[]'`). Without parsing, the whole string becomes one opaque label and `'[]'`
is NOT dropped. Added a `parse_json_list` transform (`avex/data/parse_json_list.py`, imported in
`avex/data/dataset.py`) that decodes the column first. Transforms need a `from_config` classmethod
and must import from `alp_data` (not `esp_data`) — the installed package is `alp_data`.

## 5. Encoder input length vs dataset content cap (two separate knobs)
- **Encoder input** is right-padded to `model_spec.audio_config.target_length_seconds` (10 s for
  BEATs) for EVERY task — `Collater` Step 2 (`dataset.py:318`), `pad_or_window` right-pads via
  `F.pad(wav,(0,pad_len))`. Repertoire (no cap) → `(992,768)` = 10 s at 32 kHz. Combined with masked
  pooling, padding is excluded. This is what the encoder expects; don't confuse it with:
- **Content cap** = dataset `audio_max_length_seconds` (Step 1) — how much *real* audio is used
  before padding (BEANS: dog/CBI 10 s, esc50/bat/detection 5 s, mosquito/watkins 3 s; BirdSet 5 s).
  To use up to 10 s of real content, raise these caps — but that changes results and needs all
  models rerun.

## 6. Data must come from the alp-data GCS backend, not local paths
Use `dataset_name: <name>` + `split:` and **omit `data_root`** (or set the dataset's `gs://` root).
The stock `benchmark_beans.yml`/`beans.yml` pin `/scratch-representation-learning/...` which does not
exist here → use GCS-native configs. `alp_data` (renamed from `esp_data`) is installed by `uv sync`
on the cluster, not in the local `.venv`.
- **Speed:** `CLOUDPATHLIB_FORCE_OVERWRITE_FROM_CLOUD=1` re-downloads every file every run (no cache)
  → very slow for multi-model runs. Drop it to enable caching.

## 7. Dataset facts discovered
- BEANS/CBI/watkins audio on `gs://esp-ml-datasets/beans/` is **not 16 kHz native** — CBI is
  **44.1 kHz**, watkins **42–166 kHz**. So a 32 kHz model gets real >8 kHz content on CBI (the trick helps).
- **BirdSet** (`gs://esp-ml-datasets/birdset/`): **no training data** (soundscape `*-test` / `*-test_5s`
  only). `*-test` has single `ebird_code` but full-length soundscapes → **OOM**. `*-test_5s` has
  `32khz_path` + multi-label `ebird_code_multilabel` (JSON, many `[]`) but empty `ebird_code`.
  → use `*-test_5s` + `parse_json_list` + `labels_from_features` (drops no-label rows via
  `allow_missing_labels=False`, default). Retrieval metric already does "shares-any-label = positive"
  and skips empty-label queries (`retrieval.py`).

## 8. Metric names (probe mode)
Valid: `accuracy, balanced_accuracy, binary_f1, multiclass_f1, mAP, roc_auc` (+ clustering handled
separately). `f1_macro`/`f1_weighted` in some data configs → `ValueError: Unknown metric` in probe
mode (retrieval/clustering ignore them). Use `multiclass_f1`.

## 9. Run-config augmentations reference dead noise paths
`beats_ft.yml` / `beats_naturelm.yml` augmentations point at
`/home/milad_.../noise/demand_10s` (missing) → `RuntimeError: Noise directory not found` when the
train dataloader is built (e.g. detection retrieval/clustering). Irrelevant to frozen retrieval →
use `augmentations: []` variants (`*_noaug.yml`).

## 10. NatureLM 32 kHz "trick" (model-specific)
BEATs keeps its 16 kHz fbank config (`sample_frequency=16000`, window 400, mel_fb [257,128]) but is
fed 32 kHz audio (`audio_config.sample_rate=32000`). Do NOT set `sample_frequency=32000` — that
rebuilds the front-end to [513,128] and silently drops the checkpoint's baked-in `fbank.window`/
`fbank.mel_fb` buffers. `finetuned_model: false` (SSL checkpoints have no predictor head).

## 11. Training with GLOBAL (post-concat) transforms — raw dicts crash `apply_transformations`
avex's `DatasetCollectionConfig.transformations` (the post-concatenation transforms in a training
data config) is typed `list | None` and, unlike alp_data's own `DatasetConfig.transformations`, had
**no validator to convert the YAML dicts into typed transform configs**. `Dataset.apply_transformations`
does `transform_from_config(cfg)` / `cfg.type`, which needs a `RegisteredTransformConfigs` object →
a raw dict raises `KeyError: <class 'dict'>` (or `AttributeError` on `.type`). So any training data
config that uses global transforms (e.g. a unified `labels_from_features` after concat) was broken.
- **Fix:** added a `field_validator("transformations", mode="after")` on `DatasetCollectionConfig`
  (`avex/data/configs.py`) mirroring alp_data's `delay_importing_reg`: parse each dict with
  `TypeAdapter(RegisteredTransformConfigs)`. Per-dataset transforms were already converted by alp_data.

## 12. Registered alp-data dataset names / AudioSet multi-label
- Dataset **names are registry keys**: `xeno-canto` uses a **hyphen** (`xeno_canto` → `KeyError: not
  registered`); `inaturalist`, `audioset`, `animalspeak`, `beans`, `birdset` are as-is. Dump the list
  with `alp_data.dataset.list_registered_datasets()` / `_dataset_registry`.
- **AudioSet `labels` is a JSON STRING** (`'["Music","Speech"]'`), same trap as BirdSet (#4). Without
  `parse_json_list` on it first, `labels_from_features` makes each full combo string one opaque label
  (~40k junk classes). Parse it per-dataset, then the global builder sees the 527 real classes.

## 13. Joint label space across datasets with different label columns (species + AudioSet)
To post-train on AudioSet (multi-label `labels`) + Xeno-canto/iNaturalist (single-label
`canonical_name`) with ONE unified multi-hot space: keep each dataset's **native** label column and
give the global transform BOTH: `labels_from_features features: [labels, canonical_name]`.
`MultiLabelFromFeatures` unions across the listed columns; a scalar string column is treated as one
atomic label (no char-iteration), a list column is iterated. This keeps every column single-typed
after `soft` concat (`labels`=List/null, `canonical_name`=str/null) — do NOT rename species into
`labels`, or the column mixes List+str and polars concat breaks. `allow_missing_labels: false` drops
no-label rows. **Verified:** iNat(9126)∪Xeno(10790) species with 6095 shared → 13821 unique species +
527 AudioSet = 14348 labels; every shared species gets exactly one id (dedup correct).

## 14. EAT (`eat_hf`) supervised post-train init
`eat_hf` always loads the HF pretrain backbone (`worstchan/EAT-base_epoch30_pretrain`) via
`AutoModel.from_pretrained`; `fairseq_weights_path` is only an OPTIONAL local-fairseq override. If the
old local SSL checkpoint path is gone, just omit `fairseq_weights_path` — the HF weights ARE the SSL
init. BCE multi-label needs no `multilabel` flag: the `Collater` auto-builds a `[B, num_labels]`
multi-hot when the `label` column is a list (`dataset.py:354-375`).

## Slurm / workflow
- Run on a compute node (venvs live on node-local `/scratch`; the login node and local machine
  can't run them). `uv sync` first; `--qos=naturelm` works on `h100-80` and `a100-40`.
- Parallelize the suite as one job per benchmark (array or separate sbatch); h100 is fastest.
- `~/agg_results.py` compiles all `evaluation_results/suite_retrieval*/results.csv` into a compact
  model × task table (retrieval ROC-AUC). Reusable configs: `configs/data_configs/benchmark_cbi.yml`,
  `benchmark_watkins.yml`, `benchmark_beans_gcs.yml`, `benchmark_birdset_retrieval.yml`,
  `individual_id_gcs.yml`, and `configs/evaluation_configs/suite_retrieval*.yml`.

## What to carry to `main` for a new model
- **Always:** fix #1 (checkpoint load) — else flat checkpoints run as random backbones.
- **If torch ≥ 2.11 + streaming/none-storage:** fix #2.
- **If padded/short-clip inputs matter:** fix #3. **If multi-label datasets:** fix #4.
- Reuse the GCS-native data configs + aggregator; write a new model_spec/run-config for the new model.
