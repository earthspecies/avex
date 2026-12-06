"""Synthetic caption datasets for CLAP training.

Loads JSONL files of synthetic acoustic captions produced by NatureLM-audio
generation pipelines and exposes them as esp-data ``Dataset`` instances.

Each JSONL row has the form::

    {
        "id": "...",
        "audio_paths": ["..."],
        "messages": [
            {"role": "user", "content": "<Audio><AudioHere></Audio>\\nDescribe..."},
            {"role": "assistant", "content": "<the caption>"}
        ],
        ...
    }

The assistant content is treated as the caption (``text_label``).
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, Iterator

import librosa
import numpy as np
import polars as pl
from esp_data import Dataset, DatasetConfig, DatasetInfo, register_dataset
from esp_data.backends import BackendType
from esp_data.io import AnyPathT, anypath, audio_stereo_to_mono, read_audio
from esp_data.io.filesystem import filesystem_from_path

logger = logging.getLogger("esp_data")


# Per-split default audio roots. Set to None for splits that already use absolute
# paths in their JSONL ``audio_paths`` field.
#
# Roots ending in "audio_16k/" map to the pre-resampled 16 kHz mirror; the
# resolver swaps any non-wav extension to .wav (the mirror only stores .wav and
# .flac for resampled audio). This avoids per-clip on-the-fly resampling at
# train time.
_DEFAULT_DATA_ROOTS: dict[str, str | None] = {
    "pseudovox": None,  # Uses absolute gs:// paths (22.05 kHz; resampled on the fly)
    "field_notes_xc": "gs://esp-ml-datasets/xeno-canto/v0.1.0/raw/audio_16k/",
    "field_notes_inat": "gs://esp-ml-datasets/inaturalist/v0.1.0/raw/",
    "f0bioacoustic": None,  # Unknown root — caller must set data_root
}


@register_dataset
class T1SyntheticCaptions(Dataset):
    """Synthetic acoustic caption dataset (T1_with_captions_train).

    Splits
    ------
    - ``pseudovox`` (~121K): pseudovox clips from AnimalSpeak; absolute GCS paths.
    - ``f0bioacoustic`` (~19K): f0 bioacoustic clips. Requires ``data_root``.
    - ``field_notes_xc`` (~7K): xeno-canto clips, captions from field notes.
    - ``field_notes_inat`` (~5K): iNaturalist clips, captions from field notes.

    Columns
    -------
    - ``audio_path``: relative or absolute path to the audio file
    - ``caption``: assistant message content (the caption)
    - ``text_label``: same as ``caption`` (set so Collater consumes it as-is)
    - ``audio_id``: identifier from the source row
    """

    info = DatasetInfo(
        name="t1_synthetic_captions",
        owner="david",
        split_paths={
            "pseudovox": (
                "gs://foundation-model-data/synthetic/T1_with_captions_train/acoustic_caption_pseudovox_v1_clean.jsonl"
            ),
            "f0bioacoustic": (
                "gs://foundation-model-data/synthetic/T1_with_captions_train/"
                "acoustic_caption_f0bioacoustic_train_unseen_v1_clean.jsonl"
            ),
            "field_notes_xc": (
                "gs://foundation-model-data/synthetic/T1_with_captions_train/"
                "acoustic_caption_field_notes_xc_train_unseen_v1_clean.jsonl"
            ),
            "field_notes_inat": (
                "gs://foundation-model-data/synthetic/T1_with_captions_train/"
                "acoustic_caption_field_notes_inat_train_unseen_v1_clean.jsonl"
            ),
        },
        version="0.1.0",
        description=(
            "Synthetic acoustic caption pairs from the NatureLM-audio T1 generation "
            "pipeline. Each row contains an audio reference and a free-form caption "
            "describing the vocalization's acoustic character."
        ),
        sources=["NatureLM-audio synthetic captioning"],
        license="CC BY",
    )

    def __init__(
        self,
        split: str = "pseudovox",
        output_take_and_give: dict[str, str] | None = None,
        sample_rate: int | None = None,
        data_root: str | AnyPathT | None = None,
        backend: BackendType = "polars",
        streaming: bool = False,
    ) -> None:
        super().__init__(output_take_and_give, backend=backend, streaming=streaming)
        self.split = split
        self.sample_rate = sample_rate
        self._data = None
        self._load()

        if data_root is None:
            default_root = _DEFAULT_DATA_ROOTS.get(split)
            self.data_root = anypath(default_root) if default_root else None
        else:
            self.data_root = anypath(data_root)

    @property
    def columns(self) -> list[str]:
        return list(self._data.columns)

    @property
    def available_splits(self) -> list[str]:
        return list(self.info.split_paths.keys())

    def _load(self) -> None:
        if self.split not in self.info.split_paths:
            raise LookupError(f"Invalid split: {self.split}. Expected one of {list(self.info.split_paths.keys())}")

        location = self.info.split_paths[self.split]

        # Read JSONL line-by-line; polars' read_ndjson struggles with the nested
        # `messages` schema across files of different shapes.
        path = anypath(location)
        fs = filesystem_from_path(path)
        rows: list[dict[str, Any]] = []
        with fs.open(str(path), "rb") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                d = json.loads(line)
                ap_list = d.get("audio_paths") or []
                if isinstance(ap_list, str):  # defensive: treat string as JSON
                    ap_list = json.loads(ap_list)
                if not ap_list:
                    continue
                audio_path = ap_list[0]

                msgs = d.get("messages") or []
                if isinstance(msgs, str):
                    msgs = json.loads(msgs)
                # The assistant message holds the caption (skip 'user' prompts)
                caption = None
                for m in msgs:
                    if isinstance(m, dict) and m.get("role") == "assistant":
                        caption = (m.get("content") or "").strip()
                        break
                if not caption:
                    continue

                audio_ids = d.get("audio_ids") or []
                if isinstance(audio_ids, str):
                    audio_ids = json.loads(audio_ids)
                audio_id = audio_ids[0] if audio_ids else ""

                rows.append(
                    {
                        "audio_path": audio_path,
                        "caption": caption,
                        "text_label": caption,
                        "audio_id": str(audio_id),
                    }
                )

        if not rows:
            raise RuntimeError(f"No usable rows found in {location}")

        df = pl.DataFrame(rows)
        # Wrap in the configured backend so transformations can run if asked
        self._data = self._backend_class(df, streaming=self._streaming)
        logger.info(
            "T1SyntheticCaptions: loaded %d rows from split=%s",
            len(rows),
            self.split,
        )

    @classmethod
    def from_config(cls, dataset_config: DatasetConfig) -> tuple["T1SyntheticCaptions", dict[str, Any]]:
        cfg = dataset_config.model_dump(exclude={"dataset_name", "transformations"})

        ds = cls(
            split=cfg["split"],
            output_take_and_give=cfg["output_take_and_give"],
            data_root=cfg["data_root"],
            sample_rate=cfg["sample_rate"],
            backend=cfg["backend"],
            streaming=cfg["streaming"],
        )

        if dataset_config.transformations:
            transform_metadata = ds.apply_transformations(dataset_config.transformations)
            return ds, transform_metadata

        return ds, {}

    def __len__(self) -> int:
        if self._data is None:
            raise RuntimeError("No split loaded. Call _load() first.")
        return len(self._data)

    def _resolve_audio_path(self, raw_path: str) -> AnyPathT:
        # Absolute path (gs://, /, etc.) — use as-is
        if raw_path.startswith("gs://") or raw_path.startswith("/"):
            return anypath(raw_path)
        if self.data_root is None:
            raise ValueError(
                f"audio_path '{raw_path}' is relative but split '{self.split}' "
                "has no data_root set. Pass data_root=... in the dataset config."
            )
        # When pointing at the pre-resampled audio_16k/ mirror, the file
        # extension is always .wav even if the original was .mp3/.flac/etc.
        if "audio_16k" in str(self.data_root):
            base, _, ext = raw_path.rpartition(".")
            if base and ext.lower() != "wav":
                raw_path = base + ".wav"
        return anypath(self.data_root) / raw_path

    def _process(self, row: dict[str, Any]) -> dict[str, Any]:
        audio_path = self._resolve_audio_path(row["audio_path"])
        audio, sample_rate = read_audio(audio_path)
        audio = audio.astype(np.float32)
        audio = audio_stereo_to_mono(audio, mono_method="average")

        if self.sample_rate is not None and sample_rate != self.sample_rate:
            audio = librosa.resample(
                y=audio,
                orig_sr=sample_rate,
                target_sr=self.sample_rate,
                scale=True,
                res_type="kaiser_best",
            )
            sample_rate = self.sample_rate

        row["audio"] = audio
        row["sample_rate"] = sample_rate

        if self.output_take_and_give:
            return {v: row[k] for k, v in self.output_take_and_give.items()}
        return row

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self._data[idx]
        return self._process(row)

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        for row in self._data:
            yield self._process(row)

    def __str__(self) -> str:
        return f"{self.info.name} (v{self.info.version}), split: {self.split}\nDescription: {self.info.description}"


# Per-split data roots for the T3 semantic captions. Use the pre-resampled
# audio_16k/ mirror so we don't pay on-the-fly resampling cost at training time.
_T3_DEFAULT_DATA_ROOTS: dict[str, str | None] = {
    "xc_train_unseen": "gs://esp-ml-datasets/xeno-canto/v0.1.0/raw/audio_16k/",
    "xc_val": "gs://esp-ml-datasets/xeno-canto/v0.1.0/raw/audio_16k/",
    "inat_train_unseen": "gs://esp-ml-datasets/inaturalist/v0.1.0/raw/",
    "inat_val": "gs://esp-ml-datasets/inaturalist/v0.1.0/raw/",
}


@register_dataset
class T3SemanticCaptions(T1SyntheticCaptions):
    """Tier-3 ('semantic') captions over Xeno-canto and iNaturalist audio.

    Each row is one audio clip + one short natural-language caption that
    typically embeds the species name (e.g. "A Yellow-legged Gull produces a
    nocturnal flight call in this recording.").

    Same JSONL loader as :class:`T1SyntheticCaptions`; only the split paths and
    default audio roots differ.
    """

    info = DatasetInfo(
        name="t3_semantic_captions",
        owner="david",
        split_paths={
            "xc_train_unseen": (
                "gs://foundation-model-data/synthetic/data-synth/tier3_semantic_caption_xc_train_unseen_v1_clean.jsonl"
            ),
            "inat_train_unseen": (
                "gs://foundation-model-data/synthetic/data-synth/"
                "tier3_semantic_caption_inat_train_unseen_v1_clean.jsonl"
            ),
            "xc_val": ("gs://foundation-model-data/synthetic/data-synth/tier3_semantic_caption_xc_val_v1_clean.jsonl"),
            "inat_val": (
                "gs://foundation-model-data/synthetic/data-synth/tier3_semantic_caption_inat_val_v1_clean.jsonl"
            ),
        },
        version="0.1.0",
        description=(
            "Tier-3 semantic captions: short audio descriptions over Xeno-canto "
            "and iNaturalist clips, typically naming the species and the call "
            "type. Used as an additional caption source for CLAP training."
        ),
        sources=["NatureLM-audio synthetic captioning (tier-3 semantic)"],
        license="CC BY",
    )

    def __init__(
        self,
        split: str = "xc_train_unseen",
        output_take_and_give: dict[str, str] | None = None,
        sample_rate: int | None = None,
        data_root: str | AnyPathT | None = None,
        backend: BackendType = "polars",
        streaming: bool = False,
    ) -> None:
        # Bypass the parent's __init__ so we can set our own data-root table
        # before calling _load (parent's __init__ uses _DEFAULT_DATA_ROOTS).
        Dataset.__init__(self, output_take_and_give, backend=backend, streaming=streaming)
        self.split = split
        self.sample_rate = sample_rate
        self._data = None
        self._load()

        if data_root is None:
            default_root = _T3_DEFAULT_DATA_ROOTS.get(split)
            self.data_root = anypath(default_root) if default_root else None
        else:
            self.data_root = anypath(data_root)
