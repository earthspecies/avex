"""Dataset transform: class-balanced subset of a multi-label dataset by capping examples per class.

Used to shrink AudioSet's share of the multi-head training corpus: its label distribution is
dominated by a few classes (Music, Speech), so a plain random subset would keep that skew.

Greedy rare-first selection: rows are visited in order of their rarest label (rarest first,
random within ties) and a row is kept while at least one of its labels still has fewer than
``max_per_class`` kept rows. Every class therefore gets ``min(max_per_class, its frequency)``
rows wherever possible; frequent classes can end above the cap only through co-occurrence with
rarer ones. At most ``n_classes * max_per_class`` rows are kept.

Registered at import time (wired in :pyfile:`avex/data/dataset.py`).
"""

from __future__ import annotations

import logging
import random
from collections import Counter
from typing import Any, Literal

from pydantic import BaseModel, Field

try:  # installed package is ``alp_data`` (renamed from ``esp_data``)
    from alp_data.transforms import register_transform
except ModuleNotFoundError:  # pragma: no cover
    from esp_data.transforms import register_transform

logger = logging.getLogger("alp_data")


def select_capped(labels: list[list[str] | None], max_per_class: int, seed: int = 42) -> tuple[list[bool], Counter]:
    """Choose rows so that each class has about ``max_per_class`` examples.

    Parameters
    ----------
    labels : list[list[str] | None]
        Label list per row; rows with no labels are dropped.
    max_per_class : int
        Target number of kept rows per class.
    seed : int
        Seed for the random tie-break.

    Returns
    -------
    tuple[list[bool], Counter]
        Keep-mask per row and the kept count per class.
    """
    freq: Counter = Counter()
    for labs in labels:
        if labs:
            freq.update(set(labs))
    rng = random.Random(seed)
    order = [i for i, labs in enumerate(labels) if labs]
    rng.shuffle(order)
    order.sort(key=lambda i: min(freq[c] for c in labels[i]))  # stable: keeps the shuffle within ties

    kept: Counter = Counter()
    mask = [False] * len(labels)
    for i in order:
        labs = set(labels[i])
        if any(kept[c] < max_per_class for c in labs):
            mask[i] = True
            kept.update(labs)
    return mask, kept


class CapPerClassConfig(BaseModel):
    """Config for the ``cap_per_class`` transform."""

    type: Literal["cap_per_class"]
    feature: str
    max_per_class: int = Field(..., ge=1)
    seed: int = 42


class CapPerClass:
    """Keep a class-balanced subset of rows (see module docstring)."""

    def __init__(self, cfg: CapPerClassConfig) -> None:
        self.cfg = cfg

    @classmethod
    def from_config(cls, cfg: CapPerClassConfig) -> "CapPerClass":
        return cls(cfg)

    def __call__(self, backend: Any) -> tuple[Any, dict]:  # noqa: ANN401
        import polars as pl

        cfg = self.cfg
        is_polars = "Polars" in type(backend).__name__
        df = backend._df
        if is_polars:
            if isinstance(df, pl.LazyFrame):
                df = df.collect()
        else:
            df = pl.from_pandas(df)
        if df.schema[cfg.feature].base_type() != pl.List:
            raise ValueError(f"cap_per_class: column {cfg.feature!r} must be a list column (parse it first)")

        mask, kept = select_capped(df[cfg.feature].to_list(), cfg.max_per_class, cfg.seed)
        out = df.filter(pl.Series(mask))
        counts = sorted(kept.values())
        metadata = {
            "rows_before": len(df),
            "rows_after": len(out),
            "n_classes": len(kept),
            "min_per_class": counts[0] if counts else 0,
            "median_per_class": counts[len(counts) // 2] if counts else 0,
            "max_per_class": counts[-1] if counts else 0,
        }
        logger.warning("cap_per_class(%s, max=%d): %s", cfg.feature, cfg.max_per_class, metadata)

        if is_polars:
            from alp_data.backends.polars_backend import PolarsBackend

            return PolarsBackend(out, streaming=False), metadata
        from alp_data.backends.pandas_backend import PandasBackend

        return PandasBackend(out.to_pandas(), streaming=False), metadata


register_transform(CapPerClassConfig, CapPerClass)
