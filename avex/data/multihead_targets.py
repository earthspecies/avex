"""Dataset transform that builds every target of the Perch-2.0-style multi-head model.

Applied AFTER concatenation (collection-level ``transformations``). It adds, per row:

* ``mh_species``   Int32  - species id, ``-1`` when the row has no species (AudioSet rows)
* ``mh_audioset``  List   - AudioSet class ids (empty for non-AudioSet rows)
* ``mh_calltype``  List   - call-type ids from free-text behaviour columns (empty if unknown)
* ``mh_lifestage`` Int32  - life-stage id, ``-1`` if unknown
* ``mh_source``    Int32  - id of the source recording for source prediction, ``-1`` if excluded
* ``label``        List   - ``[mh_species]`` or ``[]`` (keeps the standard collater path valid)

Missing labels never drop a row: they become ``-1`` / empty and the training strategy masks the
corresponding head's loss for that example.

Vocabularies were derived from an audit of xeno-canto v0.2.0, iNaturalist v0.2.0 and
animal-sound-archive (``scripts/perch2/audit_metadata.py``).

Registered at import time (wired in :pyfile:`avex/data/dataset.py`).
"""

from __future__ import annotations

import logging
import re
from typing import Any, Literal

from pydantic import BaseModel, Field

try:  # installed package is ``alp_data`` (renamed from ``esp_data``)
    from alp_data.transforms import register_transform
except ModuleNotFoundError:  # pragma: no cover
    from esp_data.transforms import register_transform

logger = logging.getLogger("alp_data")

# Ordered (first match wins) patterns applied to each comma-separated, lower-cased token of
# xeno-canto ``behavior`` / animal-sound-archive ``soundType``.
CALLTYPE_PATTERNS: list[tuple[str, str]] = [
    ("subsong", r"subsong"),
    ("nocturnal flight call", r"nocturnal flight call|\bnfc\b"),
    ("flight call", r"flight calls?$"),
    ("alarm call", r"alarm|distress|mobbing|defen[cs]e call|threatening call|aggressive call"),
    ("begging call", r"begging"),
    ("advertisement call", r"advertisement|mating call|courtship|rut call"),
    ("echolocation", r"echolocation|feeding buzz"),
    ("duet", r"duet"),
    ("imitation", r"imitation|mimicry"),
    ("drumming", r"drumming|pecking"),
    ("stridulation", r"stridulation"),
    ("mechanical sound", r"wing ?beats?|wing sound|flight sound|vibration|bill snap"),
    ("song", r"\bsong$|\bsong\b(?! ?\?)|^canto$"),
    ("call", r"^calls?$|^chamado$|call sequence|contact call|social call|interaction calls?"),
]
CALLTYPE_VOCAB: list[str] = [name for name, _ in CALLTYPE_PATTERNS]
_CALLTYPE_RE = [(name, re.compile(pat)) for name, pat in CALLTYPE_PATTERNS]

LIFESTAGE_PATTERNS: list[tuple[str, str]] = [
    ("adult", r"^adults?$|^imago$"),
    ("juvenile", r"^juv|^immature$|^subadult$"),
    ("nestling", r"^nestling$|^pullus$|^pup$|^hatchling"),
]
LIFESTAGE_VOCAB: list[str] = [name for name, _ in LIFESTAGE_PATTERNS]
_LIFESTAGE_RE = [(name, re.compile(pat)) for name, pat in LIFESTAGE_PATTERNS]


def parse_calltypes(text: str | None) -> list[str]:
    """Map free-text call-type annotations to the coarse vocabulary.

    Parameters
    ----------
    text : str | None
        e.g. ``"song, call, flight call"``.

    Returns
    -------
    list[str]
        Sorted unique vocabulary entries; empty when nothing is recognised
        (``"uncertain"``, ``"?"``, ``"aberrant"``, ``"song?"`` ...).
    """
    if not text:
        return []
    found: set[str] = set()
    for token in str(text).lower().split(","):
        token = token.strip()
        if not token or "?" in token:
            continue
        for name, pattern in _CALLTYPE_RE:
            if pattern.search(token):
                found.add(name)
                break
    return sorted(found)


def parse_lifestage(text: str | None) -> str | None:
    """Map a life-stage annotation to the vocabulary.

    Returns
    -------
    str | None
        The single matched life stage, or ``None`` if unknown or ambiguous
        (e.g. ``"diverse"``, ``"adult, juv"``).
    """
    if not text:
        return None
    found: set[str] = set()
    for token in str(text).lower().split(","):
        token = token.strip()
        for name, pattern in _LIFESTAGE_RE:
            if pattern.search(token):
                found.add(name)
                break
    return next(iter(found)) if len(found) == 1 else None


class MultiHeadTargetsConfig(BaseModel):
    """Config for the ``multihead_targets`` transform."""

    type: Literal["multihead_targets"]
    species_feature: str = "canonical_name"
    audioset_feature: str | None = "labels"
    calltype_features: list[str] = Field(default_factory=lambda: ["behavior", "soundType"])
    lifestage_features: list[str] = Field(default_factory=lambda: ["lifeStage"])
    source_feature: str | None = "32khz_path"
    # Rows where this column is non-null get no source id (keeps AudioSet's ~1.7M clips out of
    # the source-prediction head). Set to null to include every row.
    source_exclude_if_present: str | None = "labels"
    # Train-fitted maps, pinned onto val/test by avex.data.dataset._build_datasets.
    label_maps: dict[str, dict[str, int]] | None = None
    fit_sources: bool = True
    # Columns holding the recordist's list of background species (first one present is used).
    background_features: list[str] = Field(default_factory=lambda: ["background_species_gbif", "Associated Taxa"])
    # BirdCODE detections as pseudolabels (parquet built by
    # scripts/perch2/build_birdcode_pseudolabels.py). Adds per-row event lists
    # (mh_ev_begin / mh_ev_end / mh_ev_species) that the train collater uses to pick crops
    # containing a detection and to label each crop with the species detected inside it.
    pseudolabel_path: str | None = None
    pseudolabel_min_score: float = 0.4
    pseudolabel_xc_feature: str = "xc_id"
    pseudolabel_inat_feature: str = "originals_path"
    # Fast-feedback mode: keep only rows whose species is in this JSON file (a list, or a dict
    # with a "species" list), then cap the number of recordings per species (train only; the
    # cap is dropped for val/test by avex.data.dataset._build_datasets).
    species_allowlist_path: str | None = None
    # Species to remove from every source (rows are dropped). Used to keep the BEANS-Zero unseen taxa out of the
    # sources that have no unseen-safe split (animal-sound-archive, observation.org).
    species_denylist_path: str | None = None
    # Keep rows that have no species at all (e.g. AudioSet clips used as background / mix-ins).
    allowlist_keep_unlabelled: bool = False
    max_per_species: int | None = None
    cap_seed: int = 42
    # Long-tail simulation (train only, needs max_per_species): species at position r (1-based)
    # of the allowlist file keeps at most max(longtail_min, max_per_species * r**-longtail_alpha)
    # recordings, so the file order decides which species are common and which are rare.
    longtail_alpha: float | None = None
    longtail_min: int = 8
    # Re-sampling of the (possibly long-tailed) train rows by repeating / dropping recordings:
    #   resample_power b: species i gets a share proportional to n_i**b of the same total
    #     (1 = natural, 0.5 = square-root, 0 = class-balanced);
    #   upsample_threshold / upsample_max_repeats: alp-data's long_tail_upsample rule - a species
    #     with n < threshold is repeated up to min(threshold, n * max_repeats) rows.
    resample_power: float | None = None
    upsample_threshold: int | None = None
    upsample_max_repeats: int = 4
    # Finer-grained auxiliary task: one class per (species, set of coarse call types), for rows
    # that have both. Adds the single-index head "fine".
    fine_labels: bool = False
    # Finer-grained auxiliary task from an external per-recording label file (e.g. clusters of
    # each species' training clips, scripts/perch2/fineclusters_cluster.py): a parquet with
    # columns ``key`` (``xc:<xc_id>`` / ``inat:<originals_path stem>`` as for pseudolabels, else
    # ``path:<fine_label_path_feature>``), ``species`` and ``cluster``. One "fine" class per
    # (species, cluster); rows whose species differs from the file's get no fine label.
    # Takes precedence over ``fine_labels``. Off (None) by default.
    fine_label_path: str | None = None
    fine_label_path_feature: str = "32khz_path"
    # Time-local fine targets (needs fine_label_path): a parquet of labelled events with columns
    # key, species, begin, end (seconds in the recording), cluster (e.g. call-type clusters of the
    # recording's own-species BirdCODE calls, scripts/perch2/callclusters_cluster.py). Adds per-row
    # lists mh_fev_begin / mh_fev_end / mh_fev_fine; the train collater then labels each
    # pseudolabel-guided crop with the fine classes of the events inside it (falling back to the
    # recording's ``mh_fine``). Off (None) by default.
    fine_event_path: str | None = None
    # Drop rows where any of these columns is null/empty (e.g. recordings without a pre-resampled
    # 32 kHz file: their originals can be mp3/m4a, which the loader cannot decode from GCS).
    require_features: list[str] = Field(default_factory=list)
    # Keep a random fraction of the rows (smoke tests). Applied before any map is fitted.
    subset_fraction: float | None = None
    subset_seed: int = 42
    # Target-focus filter (e.g. regional fine-tuning; off by default). Applied to the TRAIN rows AFTER every label map
    # and the source ids are fitted, so head sizes stay those of the full corpus (a checkpoint trained on it loads
    # unchanged). A row is kept if its species is in ``focus_species_path`` (JSON list, or dict with "species") OR its
    # coordinates (``focus_latlon_features``) fall in one of ``focus_boxes`` ([lat_min, lat_max, lon_min, lon_max]).
    # Rows with neither (e.g. AudioSet) are dropped unless ``focus_keep_unlabelled``. Not applied to val/test (maps pinned).
    focus_species_path: str | None = None
    focus_boxes: list[list[float]] | None = None
    focus_latlon_features: list[str] = Field(default_factory=lambda: ["latitudeDecimal", "longitudeDecimal"])
    focus_keep_unlabelled: bool = False


class MultiHeadTargets:
    """Build all multi-head targets (see module docstring)."""

    def __init__(self, cfg: MultiHeadTargetsConfig) -> None:
        self.cfg = cfg

    @classmethod
    def from_config(cls, cfg: MultiHeadTargetsConfig) -> "MultiHeadTargets":
        return cls(cfg)

    def __call__(self, backend: Any) -> tuple[Any, dict]:  # noqa: ANN401, C901
        import polars as pl

        cfg = self.cfg
        is_polars = "Polars" in type(backend).__name__
        df = backend._df
        if is_polars:
            if isinstance(df, pl.LazyFrame):
                df = df.collect()
        else:
            df = pl.from_pandas(df)
        if cfg.subset_fraction is not None and 0 < cfg.subset_fraction < 1:
            df = df.sample(fraction=cfg.subset_fraction, seed=cfg.subset_seed, shuffle=False)
        for feat in cfg.require_features:
            if feat in df.columns:
                before = len(df)
                col = pl.col(feat)
                df = df.filter(col.is_not_null() & (col.cast(pl.Utf8).str.strip_chars() != ""))
                if len(df) != before:
                    logger.warning("multihead_targets: dropped %d rows with empty %r", before - len(df), feat)
        if getattr(cfg, "species_denylist_path", None):
            import json

            with open(cfg.species_denylist_path) as fh:
                deny = json.load(fh)
            deny = deny["species"] if isinstance(deny, dict) else deny
            before = len(df)
            col = pl.col(cfg.species_feature).cast(pl.Utf8)
            df = df.filter(col.is_null() | ~col.is_in(list(deny)))
            logger.info(
                "multihead_targets: species denylist (%d species) removed %d of %d rows",
                len(deny),
                before - len(df),
                before,
            )
        if cfg.species_allowlist_path:
            import json

            with open(cfg.species_allowlist_path) as fh:
                allow = json.load(fh)
            allow = allow["species"] if isinstance(allow, dict) else allow
            before = len(df)
            keep = pl.col(cfg.species_feature).cast(pl.Utf8).is_in(list(allow))
            if cfg.allowlist_keep_unlabelled:
                keep = keep | pl.col(cfg.species_feature).is_null()
            df = df.filter(keep)
            if cfg.max_per_species:
                sp = pl.col(cfg.species_feature)
                if cfg.longtail_alpha:
                    caps = {
                        name: max(cfg.longtail_min, int(round(cfg.max_per_species * (r + 1) ** -cfg.longtail_alpha)))
                        for r, name in enumerate(allow)
                    }
                    cap_expr = sp.cast(pl.Utf8).replace_strict(caps, default=cfg.max_per_species, return_dtype=pl.Int64)
                else:
                    cap_expr = pl.lit(cfg.max_per_species, dtype=pl.Int64)
                df = (
                    df.with_columns(
                        pl.int_range(pl.len()).shuffle(seed=cfg.cap_seed).over(cfg.species_feature).alias("_mh_rank")
                    )
                    .filter((pl.col("_mh_rank") < cap_expr) | sp.is_null())
                    .drop("_mh_rank")
                )
                if cfg.resample_power is not None or cfg.upsample_threshold:
                    counts = df.filter(sp.is_not_null()).group_by(cfg.species_feature).len()
                    names, ns = counts[cfg.species_feature].to_list(), counts["len"].to_list()
                    if cfg.resample_power is not None:
                        wts = [n**cfg.resample_power for n in ns]
                        scale = sum(ns) / sum(wts)
                        target = {k: max(1, int(round(w * scale))) for k, w in zip(names, wts, strict=True)}
                    else:
                        target = {
                            k: n
                            if n >= cfg.upsample_threshold
                            else min(cfg.upsample_threshold, n * cfg.upsample_max_repeats)
                            for k, n in zip(names, ns, strict=True)
                        }
                    # row j of a species (random order) is kept ceil((target - j) / n) times
                    df = (
                        df.with_columns(
                            pl.int_range(pl.len()).shuffle(seed=cfg.cap_seed + 1).over(cfg.species_feature).alias("_j"),
                            pl.len().over(cfg.species_feature).alias("_n"),
                            sp.cast(pl.Utf8).replace_strict(target, default=None, return_dtype=pl.Int64).alias("_t"),
                        )
                        .with_columns(
                            pl.when(pl.col("_t").is_null())
                            .then(1)
                            .otherwise(((pl.col("_t") - pl.col("_j") + pl.col("_n") - 1) // pl.col("_n")).clip(0))
                            .alias("_rep")
                        )
                        .filter(pl.col("_rep") > 0)
                    )
                    import numpy as np

                    rows = np.repeat(np.arange(len(df)), df["_rep"].to_numpy())
                    df = df[rows].drop(["_j", "_n", "_t", "_rep"])
                    logger.warning(
                        "multihead_targets: resampled species rows (power=%s, upsample_threshold=%s): %d -> %d rows",
                        cfg.resample_power,
                        cfg.upsample_threshold,
                        sum(ns),
                        len(df),
                    )
            logger.warning(
                "multihead_targets: species allowlist (%d species, cap %s) kept %d of %d rows",
                len(allow),
                cfg.max_per_species,
                len(df),
                before,
            )
        n = len(df)
        pinned = cfg.label_maps or {}
        maps: dict[str, dict[str, int]] = {}
        new_cols: list[pl.Expr] = []

        # ---- species ---- #
        if cfg.species_feature in df.columns:
            col = pl.col(cfg.species_feature).cast(pl.Utf8)
            maps["species"] = pinned.get("species") or {
                v: i
                for i, v in enumerate(sorted(df[cfg.species_feature].drop_nulls().cast(pl.Utf8).unique().to_list()))
            }
            new_cols.append(
                col.replace_strict(maps["species"], default=None, return_dtype=pl.Int32)
                .fill_null(-1)
                .alias("mh_species")
            )
        else:
            maps["species"] = pinned.get("species") or {}
            new_cols.append(pl.lit(-1, dtype=pl.Int32).alias("mh_species"))

        # ---- AudioSet (list column) ---- #
        empty_list = pl.lit([], dtype=pl.List(pl.Int32))
        feat = cfg.audioset_feature
        if feat and feat in df.columns:
            if df.schema[feat].base_type() != pl.List:
                raise ValueError(
                    f"multihead_targets: column {feat!r} must be a list column; apply `parse_json_list` "
                    "to the AudioSet dataset first."
                )
            maps["audioset"] = pinned.get("audioset") or {
                v: i for i, v in enumerate(sorted(df[feat].explode().drop_nulls().cast(pl.Utf8).unique().to_list()))
            }
            new_cols.append(
                pl.col(feat)
                .list.eval(
                    pl.element().cast(pl.Utf8).replace_strict(maps["audioset"], default=None, return_dtype=pl.Int32)
                )
                .list.drop_nulls()
                .fill_null(empty_list)
                .alias("mh_audioset")
            )
        else:
            maps["audioset"] = pinned.get("audioset") or {}
            new_cols.append(empty_list.alias("mh_audioset"))

        # ---- call type (free text -> coarse multi-label vocabulary) ---- #
        maps["calltype"] = pinned.get("calltype") or {v: i for i, v in enumerate(CALLTYPE_VOCAB)}
        ct_feats = [f for f in cfg.calltype_features if f in df.columns]
        if ct_feats:
            df = df.with_columns(
                pl.concat_str([pl.col(f).cast(pl.Utf8) for f in ct_feats], separator=",", ignore_nulls=True).alias(
                    "_mh_ct_raw"
                )
            )
            uniq = df["_mh_ct_raw"].drop_nulls().unique().to_list()
            lookup = pl.DataFrame(
                {
                    "_mh_ct_raw": uniq,
                    "mh_calltype": [
                        [maps["calltype"][c] for c in parse_calltypes(u) if c in maps["calltype"]] for u in uniq
                    ],
                },
                schema={"_mh_ct_raw": pl.Utf8, "mh_calltype": pl.List(pl.Int32)},
            )
            df = df.join(lookup, on="_mh_ct_raw", how="left", maintain_order="left").drop("_mh_ct_raw")
            new_cols.append(pl.col("mh_calltype").fill_null(empty_list))
        else:
            new_cols.append(empty_list.alias("mh_calltype"))

        # ---- life stage ---- #
        maps["lifestage"] = pinned.get("lifestage") or {v: i for i, v in enumerate(LIFESTAGE_VOCAB)}
        ls_feats = [f for f in cfg.lifestage_features if f in df.columns]
        if ls_feats:
            df = df.with_columns(
                pl.concat_str([pl.col(f).cast(pl.Utf8) for f in ls_feats], separator=",", ignore_nulls=True).alias(
                    "_mh_ls_raw"
                )
            )
            uniq = df["_mh_ls_raw"].drop_nulls().unique().to_list()
            ls_map = {}
            for u in uniq:
                stage = parse_lifestage(u)
                if stage is not None and stage in maps["lifestage"]:
                    ls_map[u] = maps["lifestage"][stage]
            if ls_map:
                expr = pl.col("_mh_ls_raw").replace_strict(ls_map, default=None, return_dtype=pl.Int32).fill_null(-1)
            else:
                expr = pl.lit(-1, dtype=pl.Int32)
            df = df.with_columns(expr.alias("mh_lifestage")).drop("_mh_ls_raw")
        else:
            new_cols.append(pl.lit(-1, dtype=pl.Int32).alias("mh_lifestage"))

        # ---- recordist-listed background species (recording-level, no timestamps) ---- #
        # xeno-canto: `background_species_gbif` (GBIF names) or `Associated Taxa`
        # ("has background sounds: A|B"). Names outside the label space are dropped.
        bg_feat = next((f for f in cfg.background_features if f in df.columns), None)
        if bg_feat:
            uniq = df[bg_feat].drop_nulls().cast(pl.Utf8).unique().to_list()

            def _bg_ids(text: str) -> list[int]:
                text = text.split(":", 1)[1] if text.lower().startswith("has background") and ":" in text else text
                names = [t.strip().strip("[]'\" ") for t in re.split(r"[|;,]", text)]
                return sorted({maps["species"][n] for n in names if n in maps["species"]})

            lookup = pl.DataFrame(
                {"_mh_bg_raw": uniq, "mh_bg_listed": [_bg_ids(u) for u in uniq]},
                schema={"_mh_bg_raw": pl.Utf8, "mh_bg_listed": pl.List(pl.Int32)},
            )
            df = (
                df.with_columns(pl.col(bg_feat).cast(pl.Utf8).alias("_mh_bg_raw"))
                .join(lookup, on="_mh_bg_raw", how="left", maintain_order="left")
                .drop("_mh_bg_raw")
            )
            new_cols.append(pl.col("mh_bg_listed").fill_null(empty_list))
        else:
            new_cols.append(empty_list.alias("mh_bg_listed"))

        # ---- source recording id ---- #
        num_sources = 0
        if cfg.fit_sources and cfg.source_feature and cfg.source_feature in df.columns:
            key = pl.col(cfg.source_feature).cast(pl.Utf8)
            excl = cfg.source_exclude_if_present
            if excl and excl in df.columns:
                key = pl.when(pl.col(excl).is_null()).then(key).otherwise(None)
            new_cols.append((key.rank("dense") - 1).cast(pl.Int32).fill_null(-1).alias("mh_source"))
        else:
            new_cols.append(pl.lit(-1, dtype=pl.Int32).alias("mh_source"))

        df = df.with_columns(new_cols)
        if cfg.fine_labels:
            fine_key = (
                pl.when((pl.col("mh_species") >= 0) & (pl.col("mh_calltype").list.len() > 0))
                .then(
                    pl.concat_str(
                        [
                            pl.col("mh_species").cast(pl.Utf8),
                            pl.col("mh_calltype").list.sort().cast(pl.List(pl.Utf8)).list.join("_"),
                        ],
                        separator="|",
                    )
                )
                .otherwise(None)
            )
            df = df.with_columns(fine_key.alias("_mh_fine_key"))
            maps["fine"] = pinned.get("fine") or {
                v: i for i, v in enumerate(sorted(df["_mh_fine_key"].drop_nulls().unique().to_list()))
            }
            df = df.with_columns(
                pl.col("_mh_fine_key")
                .replace_strict(maps["fine"], default=None, return_dtype=pl.Int32)
                .fill_null(-1)
                .alias("mh_fine")
            ).drop("_mh_fine_key")
        fine_stats: dict[str, Any] = {}
        if getattr(cfg, "fine_label_path", None):
            df, maps["fine"], fine_stats = self._join_fine_labels(df, pinned.get("fine"))
        pseudo_stats: dict[str, Any] = {}
        if cfg.pseudolabel_path:
            df, pseudo_stats = self._join_pseudolabels(df, maps["species"])
        df = df.with_columns(
            pl.concat_list(pl.col("mh_species")).list.eval(pl.element().filter(pl.element() >= 0)).alias("label")
        )
        if cfg.fit_sources:
            num_sources = int(df["mh_source"].max()) + 1 if n else 0
        if (getattr(cfg, "focus_species_path", None) or getattr(cfg, "focus_boxes", None)) and not cfg.label_maps:
            df = self._focus_filter(df)
            n = len(df)

        stats = {
            "rows": n,
            "species": int((df["mh_species"] >= 0).sum()),
            "audioset": int((df["mh_audioset"].list.len() > 0).sum()),
            "calltype": int((df["mh_calltype"].list.len() > 0).sum()),
            "lifestage": int((df["mh_lifestage"] >= 0).sum()),
            "source": int((df["mh_source"] >= 0).sum()),
        }
        logger.warning(
            "multihead_targets: labelled rows %s | classes %s | num_sources=%d",
            stats,
            {k: len(v) for k, v in maps.items()},
            num_sources,
        )

        metadata = {
            "label_maps": maps,
            "head_sizes": {k: len(v) for k, v in maps.items()},
            "num_sources": num_sources,
            "label_map": maps["species"],
            "num_classes": len(maps["species"]),
            "stats": {**stats, **pseudo_stats, **fine_stats},
            "has_pseudolabels": bool(cfg.pseudolabel_path),
            "has_fine_events": bool(getattr(cfg, "fine_label_path", None) and getattr(cfg, "fine_event_path", None)),
        }
        if is_polars:
            from alp_data.backends.polars_backend import PolarsBackend

            return PolarsBackend(df, streaming=False), metadata
        from alp_data.backends.pandas_backend import PandasBackend

        return PandasBackend(df.to_pandas(), streaming=False), metadata

    def _focus_filter(self, df: Any) -> Any:  # noqa: ANN401
        """Keep the train rows of the target species / region (see ``focus_*`` in the config).

        Returns
        -------
        Any
            The filtered polars frame.
        """
        import json

        import polars as pl

        cfg = self.cfg
        keep = pl.lit(False)
        parts = {}
        if cfg.focus_species_path and cfg.species_feature in df.columns:
            with open(cfg.focus_species_path) as fh:
                sp = json.load(fh)
            sp = sp["species"] if isinstance(sp, dict) else sp
            e = pl.col(cfg.species_feature).cast(pl.Utf8).is_in(list(sp)).fill_null(False)
            parts["species"] = e
            keep = keep | e
        lat_c, lon_c = (cfg.focus_latlon_features + [None, None])[:2]
        if cfg.focus_boxes and lat_c in df.columns and lon_c in df.columns:
            lat = pl.col(lat_c).cast(pl.Float64, strict=False)
            lon = pl.col(lon_c).cast(pl.Float64, strict=False)
            e = pl.lit(False)
            for la0, la1, lo0, lo1 in cfg.focus_boxes:
                e = e | lat.is_between(la0, la1) & lon.is_between(lo0, lo1)
            e = e.fill_null(False)
            parts["region"] = e
            keep = keep | e
        if cfg.focus_keep_unlabelled:
            keep = keep | (pl.col("mh_species") < 0)
        before = len(df)
        counts = df.select([v.sum().alias(k) for k, v in parts.items()]).row(0, named=True) if parts else {}
        df = df.filter(keep)
        logger.warning("multihead_targets: focus filter kept %d of %d train rows (matches: %s)", len(df), before, counts)
        return df

    def _join_pseudolabels(self, df: Any, species_map: dict[str, int]) -> tuple[Any, dict]:  # noqa: ANN401
        """Attach BirdCODE detection events to each recording.

        Events whose species is not in the label map or whose score is below the threshold are
        dropped. Recordings are matched by ``xc:<xc_id>`` or ``inat:<originals_path stem>``.

        Returns
        -------
        tuple[Any, dict]
            The frame with ``mh_ev_begin`` / ``mh_ev_end`` / ``mh_ev_species`` list columns
            (empty lists when a recording has no usable detection) and join statistics.

        Raises
        ------
        ValueError
            If ``pseudolabel_path`` is set but the data has neither join column.
        """
        import polars as pl

        cfg = self.cfg
        ev = pl.read_parquet(cfg.pseudolabel_path).explode(["begin", "end", "species", "score"])
        n_events = len(ev)
        ev = ev.with_columns(
            pl.col("species").replace_strict(species_map, default=None, return_dtype=pl.Int32).alias("sp")
        )
        n_named = int(ev["sp"].is_not_null().sum())
        ev = ev.filter(pl.col("sp").is_not_null() & (pl.col("score") >= cfg.pseudolabel_min_score))
        ev = (
            ev.sort(["key", "begin"])
            .group_by("key", maintain_order=True)
            .agg(
                pl.col("begin").alias("mh_ev_begin"),
                pl.col("end").alias("mh_ev_end"),
                pl.col("sp").alias("mh_ev_species"),
            )
        )

        key_exprs = []
        if cfg.pseudolabel_xc_feature in df.columns:
            xc = pl.col(cfg.pseudolabel_xc_feature)
            key_exprs.append(pl.when(xc.is_not_null()).then(pl.lit("xc:") + xc.cast(pl.Int64).cast(pl.Utf8)))
        if cfg.pseudolabel_inat_feature in df.columns:
            inat = pl.col(cfg.pseudolabel_inat_feature).cast(pl.Utf8)
            stem = inat.str.replace(r"^audio/", "").str.replace(r"\.[A-Za-z0-9]+$", "")
            key_exprs.append(pl.when(inat.is_not_null()).then(pl.lit("inat:") + stem))
        if not key_exprs:
            raise ValueError("pseudolabel_path is set but neither join column is present in the data")
        df = df.with_columns(pl.coalesce(key_exprs).alias("_mh_ev_key"))
        n_keyed = int(df["_mh_ev_key"].is_not_null().sum())
        df = df.join(ev, left_on="_mh_ev_key", right_on="key", how="left", maintain_order="left").drop("_mh_ev_key")
        n_joined = int(df["mh_ev_species"].is_not_null().sum())
        df = df.with_columns(
            pl.col("mh_ev_begin").fill_null(pl.lit([], dtype=pl.List(pl.Float32))),
            pl.col("mh_ev_end").fill_null(pl.lit([], dtype=pl.List(pl.Float32))),
            pl.col("mh_ev_species").fill_null(pl.lit([], dtype=pl.List(pl.Int32))),
        )
        stats = {
            "pseudo_events_total": n_events,
            "pseudo_events_species_in_map": n_named,
            "pseudo_rows_with_join_key": n_keyed,
            "pseudo_rows_with_events": n_joined,
            "pseudo_events_joined": int(df["mh_ev_species"].list.len().sum()),
        }
        logger.warning("multihead_targets pseudolabels: %s", stats)
        return df, stats

    def _join_fine_labels(
        self,
        df: Any,  # noqa: ANN401
        pinned: dict[str, int] | None,
    ) -> tuple[Any, dict[str, int], dict]:  # noqa: ANN401
        """Attach per-recording fine classes from ``fine_label_path`` (see the config field).

        Returns
        -------
        tuple[Any, dict[str, int], dict]
            The frame with an ``mh_fine`` column (``-1`` = no fine label), the fine label map
            (``"<species>|<cluster>"`` -> id; the pinned one on val/test) and join statistics.

        Raises
        ------
        ValueError
            If ``fine_label_path`` is set but the data has no join column.
        """
        import polars as pl

        cfg = self.cfg
        lab = pl.read_parquet(cfg.fine_label_path).select(
            pl.col("key").cast(pl.Utf8),
            pl.col("species").cast(pl.Utf8).alias("_mh_fl_species"),
            (pl.col("species").cast(pl.Utf8) + "|" + pl.col("cluster").cast(pl.Utf8)).alias("_mh_fl_class"),
        )
        lab = lab.unique(subset="key", keep="first")
        key_exprs = []
        if cfg.pseudolabel_xc_feature in df.columns:
            xc = pl.col(cfg.pseudolabel_xc_feature)
            key_exprs.append(pl.when(xc.is_not_null()).then(pl.lit("xc:") + xc.cast(pl.Int64).cast(pl.Utf8)))
        if cfg.pseudolabel_inat_feature in df.columns:
            inat = pl.col(cfg.pseudolabel_inat_feature).cast(pl.Utf8)
            stem = inat.str.replace(r"^audio/", "").str.replace(r"\.[A-Za-z0-9]+$", "")
            key_exprs.append(pl.when(inat.is_not_null()).then(pl.lit("inat:") + stem))
        pfeat = getattr(cfg, "fine_label_path_feature", None)
        if pfeat and pfeat in df.columns:
            pcol = pl.col(pfeat).cast(pl.Utf8)
            key_exprs.append(pl.when(pcol.is_not_null()).then(pl.lit("path:") + pcol))
        if not key_exprs:
            raise ValueError("fine_label_path is set but the data has no join column")
        if "mh_fine" in df.columns:
            df = df.drop("mh_fine")
        df = df.with_columns(pl.coalesce(key_exprs).alias("_mh_fl_key"))
        df = df.join(lab, left_on="_mh_fl_key", right_on="key", how="left", maintain_order="left")
        own = pl.col(cfg.species_feature).cast(pl.Utf8) == pl.col("_mh_fl_species")
        df = df.with_columns(
            pl.when(own & (pl.col("mh_species") >= 0))
            .then(pl.col("_mh_fl_class"))
            .otherwise(None)
            .alias("_mh_fl_class")
        )
        ev = None
        if getattr(cfg, "fine_event_path", None):
            ev = pl.read_parquet(cfg.fine_event_path).select(
                pl.col("key").cast(pl.Utf8),
                pl.col("species").cast(pl.Utf8).alias("_mh_fev_species"),
                pl.col("begin").cast(pl.Float32),
                pl.col("end").cast(pl.Float32),
                (pl.col("species").cast(pl.Utf8) + "|" + pl.col("cluster").cast(pl.Utf8)).alias("_mh_fev_class"),
            )
        classes = set(df["_mh_fl_class"].drop_nulls().unique().to_list())
        if ev is not None:
            classes |= set(ev["_mh_fev_class"].unique().to_list())
        fine_map = pinned or {v: i for i, v in enumerate(sorted(classes))}
        df = df.with_columns(
            pl.col("_mh_fl_class")
            .replace_strict(fine_map, default=None, return_dtype=pl.Int32)
            .fill_null(-1)
            .alias("mh_fine")
        ).drop(["_mh_fl_species", "_mh_fl_class"])
        stats = {}
        if ev is not None:
            ev = (
                ev.with_columns(
                    pl.col("_mh_fev_class").replace_strict(fine_map, default=None, return_dtype=pl.Int32).alias("_fid")
                )
                .filter(pl.col("_fid").is_not_null())
                .sort(["key", "begin"])
                .group_by("key", maintain_order=True)
                .agg(
                    pl.col("_mh_fev_species").first(),
                    pl.col("begin").alias("mh_fev_begin"),
                    pl.col("end").alias("mh_fev_end"),
                    pl.col("_fid").alias("mh_fev_fine"),
                )
            )
            df = df.join(ev, left_on="_mh_fl_key", right_on="key", how="left", maintain_order="left")
            # only events of the row's own species, on rows that have a species
            own_ev = (pl.col(cfg.species_feature).cast(pl.Utf8) == pl.col("_mh_fev_species")) & (
                pl.col("mh_species") >= 0
            )
            df = df.with_columns(
                [
                    pl.when(own_ev).then(pl.col(c)).otherwise(None).fill_null(pl.lit([], dtype=dt)).alias(c)
                    for c, dt in (
                        ("mh_fev_begin", pl.List(pl.Float32)),
                        ("mh_fev_end", pl.List(pl.Float32)),
                        ("mh_fev_fine", pl.List(pl.Int32)),
                    )
                ]
            ).drop("_mh_fev_species")
            stats["fine_event_rows"] = int((df["mh_fev_fine"].list.len() > 0).sum())
            stats["fine_events_joined"] = int(df["mh_fev_fine"].list.len().sum())
        df = df.drop("_mh_fl_key")
        stats = {
            "fine_label_file_rows": len(lab),
            "fine_label_rows_joined": int((df["mh_fine"] >= 0).sum()),
            "fine_label_classes": len(fine_map),
            **stats,
        }
        logger.warning("multihead_targets fine labels (%s): %s", cfg.fine_label_path, stats)
        return df, fine_map, stats


register_transform(MultiHeadTargetsConfig, MultiHeadTargets)
