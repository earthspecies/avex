"""Transform: enrich a dataset with a caption column joined from a JSONL file.

Reads a JSONL where each row has ``audio_ids`` and ``messages`` (the same shape
as the synthetic-caption JSONLs), builds a ``{audio_id -> caption}`` map, and
joins it into the dataset on a configurable id column.

Useful for attaching T3 semantic captions onto the Xeno-canto / iNaturalist
metadata tables before ``text_label_from_features`` runs.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Literal

from esp_data.io import anypath
from esp_data.io.filesystem import filesystem_from_path
from esp_data.transforms import register_transform
from pydantic import BaseModel

logger = logging.getLogger("esp_data")


class AddJsonlCaptionConfig(BaseModel):
    type: Literal["add_jsonl_caption"]

    jsonl_path: str
    """gs:// or local path to a JSONL with audio_ids + messages fields."""

    left_id_column: str
    """Column on the left dataset whose value matches the JSONL ``audio_ids[0]``."""

    output_column: str = "t3_caption"
    """Name of the new caption column added to the dataset."""

    cast_left_id_to_str: bool = True
    """Cast the left id column to string before matching (T3 audio_ids are strings)."""


def _load_caption_map(jsonl_path: str) -> dict[str, str]:
    """Read JSONL and return {audio_id: caption} for the assistant message."""
    p = anypath(jsonl_path)
    fs = filesystem_from_path(p)
    out: dict[str, str] = {}
    with fs.open(str(p), "rb") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            ids = d.get("audio_ids") or []
            if isinstance(ids, str):
                ids = json.loads(ids)
            if not ids:
                continue
            audio_id = str(ids[0])

            msgs = d.get("messages") or []
            if isinstance(msgs, str):
                msgs = json.loads(msgs)
            caption = None
            for m in msgs:
                if isinstance(m, dict) and m.get("role") == "assistant":
                    caption = (m.get("content") or "").strip()
                    break
            if caption:
                out[audio_id] = caption
    return out


class AddJsonlCaption:
    def __init__(
        self,
        *,
        jsonl_path: str,
        left_id_column: str,
        output_column: str = "t3_caption",
        cast_left_id_to_str: bool = True,
    ) -> None:
        self.jsonl_path = jsonl_path
        self.left_id_column = left_id_column
        self.output_column = output_column
        self.cast_left_id_to_str = cast_left_id_to_str

    @classmethod
    def from_config(cls, cfg: AddJsonlCaptionConfig) -> "AddJsonlCaption":
        return cls(**cfg.model_dump(exclude={"type"}))

    def _build_map(self) -> dict[str, str]:
        logger.info("AddJsonlCaption: loading captions from %s", self.jsonl_path)
        m = _load_caption_map(self.jsonl_path)
        logger.info("AddJsonlCaption: loaded %d captions", len(m))
        return m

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

        if self.left_id_column not in df.columns:
            logger.warning("AddJsonlCaption: column %r not present; pass-through", self.left_id_column)
            return backend, {"matched": 0, "total": len(df)}

        cap_map = self._build_map()
        # Build a polars 2-col DataFrame for the join
        if not cap_map:
            df_out = df.with_columns(pl.lit(None, dtype=pl.Utf8).alias(self.output_column))
            return PolarsBackend(df_out, streaming=False), {"matched": 0, "total": len(df)}

        ids_col, caps_col = zip(*cap_map.items(), strict=False)
        right = pl.DataFrame(
            {"_join_id": list(ids_col), self.output_column: list(caps_col)},
            schema={"_join_id": pl.Utf8, self.output_column: pl.Utf8},
        )

        # Cast through Int64 first so float ids like 648125.0 join cleanly
        # against the string ids from the JSONL ("648125").
        left_col = pl.col(self.left_id_column)
        if df.schema[self.left_id_column].is_numeric():
            left_col = left_col.cast(pl.Int64, strict=False).cast(pl.Utf8)
        else:
            left_col = left_col.cast(pl.Utf8, strict=False)
        df_out = df.with_columns(left_col.alias("_join_id")).join(right, on="_join_id", how="left").drop("_join_id")

        n_matched = int(df_out[self.output_column].is_not_null().sum())
        logger.info(
            "AddJsonlCaption: matched %d / %d rows (output column: %s)",
            n_matched,
            len(df_out),
            self.output_column,
        )
        return PolarsBackend(df_out, streaming=False), {
            "matched": n_matched,
            "total": len(df_out),
        }

    def _apply_pandas(self, backend: Any) -> tuple[Any, dict]:
        from esp_data.backends.pandas_backend import PandasBackend

        df = backend._df
        if self.left_id_column not in df.columns:
            logger.warning("AddJsonlCaption: column %r not present; pass-through", self.left_id_column)
            return backend, {"matched": 0, "total": len(df)}

        import numpy as np

        cap_map = self._build_map()
        df = df.copy()
        col = df[self.left_id_column]
        # Cast through Int64 first for numeric ids so 648125.0 -> "648125"
        if np.issubdtype(col.dtype, np.number):
            ids = col.astype("Int64").astype(str).where(col.notna(), None)
        else:
            ids = col.astype(str)
        df[self.output_column] = ids.map(cap_map).where(lambda s: s.notna(), None)
        n_matched = int(df[self.output_column].notna().sum())
        logger.info(
            "AddJsonlCaption: matched %d / %d rows (output column: %s)",
            n_matched,
            len(df),
            self.output_column,
        )
        return PandasBackend(df), {"matched": n_matched, "total": len(df)}


register_transform(AddJsonlCaptionConfig, AddJsonlCaption)
