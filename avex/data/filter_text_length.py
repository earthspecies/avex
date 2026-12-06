"""Drop rows where a string column is empty or exceeds a max character length.

Useful for restricting AudioSetCaps captions (or other free-form text columns)
to a short subset before they reach CLAP training.
"""

from __future__ import annotations

import logging
from typing import Any, Literal, Optional

from esp_data.transforms import register_transform
from pydantic import BaseModel

logger = logging.getLogger("esp_data")


class FilterTextLengthConfig(BaseModel):
    type: Literal["filter_text_length"]

    column: str
    """Name of the string column to filter on."""

    max_chars: Optional[int] = None
    """If set, drop rows where ``len(str(column)) > max_chars``."""

    min_chars: int = 1
    """Drop rows where ``len(str(column)) < min_chars`` (default 1 → drop empty)."""


class FilterTextLength:
    def __init__(self, *, column: str, max_chars: Optional[int] = None, min_chars: int = 1) -> None:
        self.column = column
        self.max_chars = max_chars
        self.min_chars = min_chars

    @classmethod
    def from_config(cls, cfg: FilterTextLengthConfig) -> "FilterTextLength":
        return cls(**cfg.model_dump(exclude={"type"}))

    def __call__(self, backend: Any) -> tuple[Any, dict]:  # noqa: ANN401
        backend_type = type(backend).__name__
        if "Polars" in backend_type:
            return self._apply_polars(backend)
        return self._apply_pandas(backend)

    def _apply_polars(self, backend: Any) -> tuple[Any, dict]:
        import polars as pl
        from esp_data.backends.polars_backend import PolarsBackend

        df = backend._df
        if isinstance(df, pl.LazyFrame):
            df = df.collect()

        if self.column not in df.columns:
            logger.warning("FilterTextLength: column %r not present; pass-through", self.column)
            return backend, {"kept": len(df), "dropped": 0}

        n0 = len(df)
        # Treat null as length 0; cast to Utf8 to be safe
        length_expr = pl.col(self.column).cast(pl.Utf8, strict=False).str.len_chars().fill_null(0)
        cond = length_expr >= self.min_chars
        if self.max_chars is not None:
            cond = cond & (length_expr <= self.max_chars)
        df_kept = df.filter(cond)
        n1 = len(df_kept)
        logger.info(
            "FilterTextLength[%s] min=%d max=%s: kept %d / %d (dropped %d)",
            self.column,
            self.min_chars,
            self.max_chars,
            n1,
            n0,
            n0 - n1,
        )
        return PolarsBackend(df_kept, streaming=False), {"kept": n1, "dropped": n0 - n1}

    def _apply_pandas(self, backend: Any) -> tuple[Any, dict]:
        from esp_data.backends.pandas_backend import PandasBackend

        df = backend._df
        if self.column not in df.columns:
            logger.warning("FilterTextLength: column %r not present; pass-through", self.column)
            return backend, {"kept": len(df), "dropped": 0}

        n0 = len(df)
        s = df[self.column].astype(str).fillna("").str.len()
        cond = s >= self.min_chars
        if self.max_chars is not None:
            cond &= s <= self.max_chars
        df_kept = df[cond].reset_index(drop=True)
        n1 = len(df_kept)
        logger.info(
            "FilterTextLength[%s] min=%d max=%s: kept %d / %d (dropped %d)",
            self.column,
            self.min_chars,
            self.max_chars,
            n1,
            n0,
            n0 - n1,
        )
        return PandasBackend(df_kept), {"kept": n1, "dropped": n0 - n1}


register_transform(FilterTextLengthConfig, FilterTextLength)
