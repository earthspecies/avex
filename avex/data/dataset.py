"""Dataset classes and utilities for representation learning.

This module provides dataset classes and utilities for loading, processing,
and managing datasets used in representation learning tasks.
"""

from __future__ import annotations

import logging
import multiprocessing
import random
from typing import Any, Callable, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
from alp_data import (
    ConcatenatedDataset,
    Dataset,
    DatasetConfig,
    dataset_from_config,
)

# Import for its side effect: registers the ``parse_json_list`` transform
# (used to decode JSON-string multi-label columns, e.g. BirdSet ebird_code_multilabel).
import avex.data.cap_per_class  # noqa: F401 - registers cap_per_class
import avex.data.multihead_targets  # noqa: F401 - registers multihead_targets
import avex.data.observation_org_dataset  # noqa: F401 - registers observation_org (until upstream)
import avex.data.parse_json_list  # noqa: F401
from avex.data import birdset_train_splits  # noqa: F401 - registers birdset_train

# Temporary patch for AnimalSpeak for compatibility
# with dataset concatenation while relevant issue is raised in alp-data.
from avex.data.animalspeak_column_patch import (
    apply_animalspeak_column_patch,
)

apply_animalspeak_column_patch()


from torch.utils.data import DataLoader, DistributedSampler  # noqa: E402

from avex.configs import RunConfig  # noqa: E402
from avex.data.audio_utils import (  # noqa: E402
    pad_or_window,  # type: ignore
)
from avex.data.augmentations import (  # noqa: E402
    AugmentationProcessor,
    make_item_postprocessor,
)
from avex.data.configs import DatasetCollectionConfig  # noqa: E402

logger = logging.getLogger(__name__)


class AudioDataset(torch.utils.data.Dataset):
    """A wrapper around a Dataset instance for audio data.
    Allows for post-processing of audio samples after retrieval.
    """

    def __init__(
        self,
        ds: Dataset,
        metadata: dict,
        postprocessors: Optional[list[Any]] = None,
    ) -> None:
        """Initialize the AudioDataset with a Dataset instance."""
        self.ds = ds
        self.metadata = metadata
        self.postprocessors = postprocessors or []

    def __len__(self) -> int:
        """Return the number of samples in the dataset.

        Returns
        -------
        int
            The number of samples in the dataset.
        """
        # ``repeat`` > 1 makes one loader epoch cover the data several times (each visit takes a
        # new random crop), which removes most per-epoch loader/validation overhead on small sets.
        # ``index_subset`` restricts the dataset to the listed row indices (evaluation subsets).
        subset = getattr(self, "index_subset", None)
        if subset is not None:
            return len(subset)
        return len(self.ds) * int(getattr(self, "repeat", 1) or 1)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        """Get a specific sample from the dataset.

        Parameters
        ----------
        idx : int
            The index of the sample to retrieve.

        Returns
        -------
        dict[str, Any]
            A dictionary containing the audio data, text label, label, and path.
        """
        # Crop-on-read (train only; see avex/data/segment_reader.py). ``getattr`` keeps
        # datasets pickled before these attributes existed working.
        subset = getattr(self, "index_subset", None)
        if subset is not None:
            idx = subset[idx]
        elif getattr(self, "repeat", 1) and getattr(self, "repeat", 1) > 1:
            idx = idx % len(self.ds)
        seg_seconds = getattr(self, "segment_seconds", None)
        # ``skip_bad_items`` (set for multi-head training runs): an unreadable recording is
        # replaced by another random item instead of killing a multi-hour run. Each error type
        # is logged once per worker.
        attempts = 4 if getattr(self, "skip_bad_items", False) else 1
        for attempt in range(attempts):
            try:
                sample = self._getitem_segment(idx, seg_seconds) if seg_seconds else self.ds[idx]
                break
            except Exception as exc:  # noqa: BLE001
                if attempt == attempts - 1:
                    raise
                seen = self.__dict__.setdefault("_bad_item_warned", set())
                if type(exc).__name__ not in seen:
                    seen.add(type(exc).__name__)
                    logger.warning(
                        "Unreadable item %d (%s: %s); substituting a random item", idx, type(exc).__name__, exc
                    )
                idx = random.randrange(len(self.ds))

        if getattr(self, "noise_pool", None):
            sample = self._add_background_noise(sample)

        if self.postprocessors:
            for postprocessor in self.postprocessors:
                sample = postprocessor(sample)

        return sample

    def __getitems__(self, indices: list[int]) -> list[dict[str, Any]]:
        """Fetch a whole batch, optionally with a thread pool (``fetch_threads`` > 1).

        Reading a file from GCS is dominated by request latency, during which the GIL is
        released, so threads inside each DataLoader worker multiply throughput. With
        ``fast_gcs_reader`` the files are read through ``segment_reader.lean_read_gcs``.

        Returns
        -------
        list[dict[str, Any]]
            The samples, in the order of ``indices``.
        """
        if getattr(self, "adapt_prob", 0.0):
            indices = self._adaptive_indices(indices)
        threads = getattr(self, "fetch_threads", 0)
        if getattr(self, "fast_gcs_reader", False) and not getattr(self, "_lean_installed", False):
            from avex.data import segment_reader

            segment_reader.install()
            segment_reader.enable_lean_gcs(True)
            self._lean_installed = True
        if not threads or threads <= 1 or len(indices) <= 1:
            return [self[i] for i in indices]
        pool = getattr(self, "_fetch_pool", None)
        if pool is None:
            from concurrent.futures import ThreadPoolExecutor

            pool = self._fetch_pool = ThreadPoolExecutor(max_workers=int(threads))
        return list(pool.map(self.__getitem__, indices))

    def _adaptive_indices(self, indices: list[int]) -> list[int]:
        """Adaptive sampling: swap a share of the batch for recordings of poorly learned species.

        The training strategy writes a per-species difficulty (running mean of 1 - predicted
        probability on positives) to ``adapt_file`` every few steps. With probability
        ``adapt_prob`` an index is replaced by a random recording of a species drawn with
        probability proportional to difficulty ** ``adapt_gamma``.

        Returns
        -------
        list[int]
            The (partly replaced) row indices.
        """
        import os
        import time

        cache = self.__dict__.setdefault("_adapt_cache", {"t": 0.0, "p": None, "rows": None})
        if cache["rows"] is None:
            species = np.asarray(self.adapt_species)
            cache["rows"] = {int(c): np.flatnonzero(species == c) for c in np.unique(species) if c >= 0}
        now = time.time()
        if now - cache["t"] > 5.0:
            cache["t"] = now
            try:
                if os.path.exists(self.adapt_file):
                    diff = np.load(self.adapt_file)
                    classes = np.array([c for c in cache["rows"] if c < diff.size])
                    wts = np.power(np.clip(diff[classes], 1e-3, 1.0), float(getattr(self, "adapt_gamma", 1.0)))
                    cache["p"] = (classes, wts / wts.sum())
            except Exception:  # noqa: BLE001, S110  (a half-written file is simply read next time)
                pass
        if cache["p"] is None:
            return indices
        classes, probs = cache["p"]
        out = list(indices)
        for k in range(len(out)):
            if random.random() < self.adapt_prob:
                rows = cache["rows"][int(np.random.choice(classes, p=probs))]
                out[k] = int(rows[random.randrange(len(rows))])
        return out

    def __getstate__(self) -> dict[str, Any]:
        # Thread pools and per-process flags must not travel to DataLoader workers.
        state = dict(self.__dict__)
        state.pop("_adapt_cache", None)
        for key in ("_fetch_pool", "_lean_installed", "_segment_reader_installed", "_noise_warned", "_bad_item_warned"):
            state.pop(key, None)
        return state

    def _add_background_noise(self, sample: dict[str, Any]) -> dict[str, Any]:
        """Mix a random clip from the noise pool into the sample at a random SNR.

        With probability ``noise_prob`` a window of the same length is range-read from a random
        file of ``noise_pool`` (no local caching), scaled so that signal/noise power equals a
        SNR drawn uniformly from ``noise_snr_db``, and added. Labels are unchanged: the pool is
        background (traffic, ships, soundscapes without the target species), not a class.
        Failures are skipped silently after one warning per error type.

        Returns
        -------
        dict[str, Any]
            The sample, with ``audio`` possibly mixed with noise.
        """
        nocall = random.random() < getattr(self, "nocall_prob", 0.0)
        if not nocall and random.random() >= getattr(self, "noise_prob", 0.5):
            return sample
        from avex.data import segment_reader

        key = "audio" if "audio" in sample else "raw_wav"
        wav = np.asarray(sample[key], dtype=np.float32)
        if wav.ndim != 1 or wav.size == 0:
            return sample
        sr = int(sample.get("sample_rate") or 32000)
        try:
            noise, _, _ = segment_reader._read_lean_range(random.choice(self.noise_pool), wav.size / sr, None)
            noise = np.asarray(noise, dtype=np.float32)
            if noise.ndim == 2:
                noise = noise.mean(axis=1)
            if noise.size == 0:
                return sample
            if noise.size < wav.size:
                noise = np.tile(noise, int(np.ceil(wav.size / noise.size)))
            noise = noise[: wav.size]
            p_sig = float(np.mean(wav**2))
            p_noise = float(np.mean(noise**2))
            if p_sig <= 1e-10 or p_noise <= 1e-10:
                return sample
            if nocall:
                # "No-call" example (BirdSet replaces 7.5% of items this way): the item becomes
                # pure background at the original level, with every label cleared, and is flagged
                # so the BCE species loss treats it as an all-negative example.
                sample[key] = noise * np.sqrt(p_sig / p_noise)
                sample["mh_nocall"] = 1
                sample["mh_species"] = -1
                sample["mh_lifestage"] = -1
                sample["mh_source"] = -1
                for k in ("mh_calltype", "mh_audioset", "mh_ev_begin", "mh_ev_end", "mh_ev_species", "label"):
                    if k in sample:
                        sample[k] = []
                return sample
            lo, hi = getattr(self, "noise_snr_db", (-5.0, 20.0))
            snr = 10.0 ** (random.uniform(lo, hi) / 10.0)
            sample[key] = wav + noise * np.sqrt(p_sig / (p_noise * snr))
        except Exception as exc:  # noqa: BLE001
            warned = self.__dict__.setdefault("_noise_warned", set())
            if type(exc).__name__ not in warned:
                warned.add(type(exc).__name__)
                logger.warning("Background-noise mix failed (%s: %s); skipping such items", type(exc).__name__, exc)
        return sample

    def _getitem_segment(self, idx: int, seg_seconds: float) -> dict[str, Any]:
        """Fetch one sample reading only a ``seg_seconds`` window of its recording.

        With pseudolabel events on the row, the window is aimed (with probability
        ``pseudo_crop_prob``) at a detection of the recording's own species, else at any
        detection; otherwise it is uniformly random. The window's start time is stored as
        ``mh_seg_start`` so the collater can shift event times.

        Returns
        -------
        dict[str, Any]
            The sample, with ``audio`` holding at most ``seg_seconds`` of audio.
        """
        from avex.data import segment_reader

        if not getattr(self, "_segment_reader_installed", False):
            segment_reader.install()
            self._segment_reader_installed = True

        centre = None
        pseudo_prob = getattr(self, "pseudo_crop_prob", None)
        if pseudo_prob is not None and random.random() < pseudo_prob:
            try:
                row = self.ds._data[idx]
                begins = row.get("mh_ev_begin")
                if begins is not None and len(begins):
                    species = np.asarray(row.get("mh_ev_species"))
                    own = np.flatnonzero(species == row.get("mh_species", -1))
                    j = int(random.choice(own if len(own) else np.arange(len(begins))))
                    centre = (float(begins[j]) + float(row["mh_ev_end"][j])) / 2
            except Exception:  # noqa: BLE001 - planning is best-effort; fall back to a random window
                centre = None

        segment_reader.set_plan(seg_seconds, centre, getattr(self, "segment_method", "sfseek"))
        try:
            sample = self.ds[idx]
        finally:
            start = segment_reader.pop_start()
        sample["mh_seg_start"] = start
        return sample


def _build_one_dataset_split(
    cfg_list: list[DatasetConfig],
    concatenate: bool = False,
    concatenate_method: str = "soft",
) -> tuple[Dataset | None, dict[str, Any] | None]:
    """Build a single dataset split from a list of DatasetConfig objects.

    Parameters
    ----------
    cfg_list : list[DatasetConfig]
        List of dataset configurations to build.

    concatenate : bool, optional
        If True, concatenate all datasets in the list into a single dataset.
        Defaults to False.
    concatenate_method : str, optional
        Method to use for concatenation. Options are "soft", "overlap", "hard".
        Defaults to "soft".

    Returns
    -------
    tuple[Dataset, dict[str, Any]] | None
        A tuple containing the concatenated dataset and metadata if
        `concatenate` is True,
        or a single dataset and its metadata if `concatenate` is False.
        Returns None if `cfg_list` is empty.

    Raises
    ------
    ValueError
        If the dataset loading fails, e.g., due to invalid configurations.
    """
    if not cfg_list:
        return None, None

    try:
        ds_list = []
        for ds_cfg in cfg_list:
            ds, metadata = dataset_from_config(ds_cfg)
            ds_list.append((ds, metadata))

        if concatenate and len(ds_list) > 1:
            # Concatenate all training datasets into one
            ds = ConcatenatedDataset([d[0] for d in ds_list], merge_level=concatenate_method)

            return ds, ds_list[0][1]  # return first metadata as representative

        # TODO : Handle case where concatenate is False so you return a list of datasets
        else:
            return ds_list[0]
    except Exception as e:
        raise ValueError(f"Failed to load training datasets.Error: {e}\nCheck your dataset configurations.") from e


def _build_datasets(
    cfg: DatasetCollectionConfig,
    postprocessors: list[Callable],
    label_type: str,
) -> list[AudioDataset]:
    """Build datasets from the provided configuration.
    Parameters
    ----------
    cfg : DatasetCollectionConfig
        The configuration containing dataset specifications.

    postprocessors : list[Callable]
        List of postprocessors to apply to the datasets.

    Returns
    -------
    """
    # Build train
    train_ds, train_metadata = _build_one_dataset_split(
        cfg.train_datasets, cfg.concatenate_train, cfg.concatenate_method
    )

    if cfg.transformations:
        additional_metadata = train_ds.apply_transformations(cfg.transformations)
        if additional_metadata:
            train_metadata = train_metadata or {}
            train_metadata.update(additional_metadata)

    # Build validation
    val_ds, _ = _build_one_dataset_split(cfg.val_datasets, cfg.concatenate_val, cfg.concatenate_method)

    # Build test
    test_ds, _ = _build_one_dataset_split(cfg.test_datasets, cfg.concatenate_test, cfg.concatenate_method)

    # Extract label information from transform metadata
    label_map = {}
    num_classes = 0

    def _val_test_transforms(transforms: list, fitted_label_map: dict) -> list:
        """Pin the train-fitted label_map onto the label-building transform so val/test
        reuse the SAME class->id mapping as train (otherwise each split rebuilds its own
        map and the ids silently disagree with the model's output layer).

        Returns
        -------
        list
            The transforms with the train label_map injected into the label builder.
        """
        out = []
        for t in transforms:
            if getattr(t, "type", None) == "multihead_targets":
                # val/test reuse every train-fitted map; source ids only exist for train.
                out.append(
                    t.model_copy(
                        update={
                            "label_maps": fitted_label_map,
                            "fit_sources": False,
                            "pseudolabel_path": None,
                            "max_per_species": None,
                        }
                    )
                )
            elif getattr(t, "type", None) in ("labels_from_features", "label_from_feature") and (
                "label_map" in getattr(type(t), "model_fields", {})
            ):
                out.append(t.model_copy(update={"label_map": fitted_label_map}))
            elif getattr(t, "type", None) == "long_tail_upsample":
                continue  # re-sampling is for training rows only
            else:
                out.append(t)
        return out

    multihead_metadata: dict[str, Any] | None = None

    # Perch-2.0-style multi-head targets (several label spaces + source ids)
    if "multihead_targets" in train_metadata:
        mh = train_metadata["multihead_targets"]
        label_map = mh["label_map"]
        num_classes = mh["num_classes"]
        multihead_metadata = {
            "label_maps": mh["label_maps"],
            "head_sizes": mh["head_sizes"],
            "num_sources": mh["num_sources"],
            "stats": mh["stats"],
            "has_pseudolabels": mh.get("has_pseudolabels", False),
        }
        if val_ds and cfg.transformations:
            val_ds.apply_transformations(_val_test_transforms(cfg.transformations, mh["label_maps"]))
        if test_ds and cfg.transformations:
            test_ds.apply_transformations(_val_test_transforms(cfg.transformations, mh["label_maps"]))

    # Handle multi-label case - check for labels_from_features transform metadata
    elif "labels_from_features" in train_metadata:
        label_transform_metadata = train_metadata["labels_from_features"]
        label_map = label_transform_metadata.get("label_map", {})
        if "num_classes" in label_transform_metadata and label_transform_metadata["num_classes"] > 0:
            num_classes = label_transform_metadata["num_classes"]
        else:
            num_classes = len(label_map)

        # Apply same transformations to val/test, reusing the train-fitted label_map
        if val_ds and cfg.transformations:
            val_ds.apply_transformations(_val_test_transforms(cfg.transformations, label_map))
        if test_ds and cfg.transformations:
            test_ds.apply_transformations(_val_test_transforms(cfg.transformations, label_map))

    # Handle single-label case - check for label_from_feature transform metadata
    elif "label_from_feature" in train_metadata:
        label_transform_metadata = train_metadata["label_from_feature"]
        label_map = label_transform_metadata.get("label_map", {})
        if "num_classes" in label_transform_metadata and label_transform_metadata["num_classes"] > 0:
            num_classes = label_transform_metadata["num_classes"]
        else:
            num_classes = len(label_map)

        # Apply same transformations to val/test, reusing the train-fitted label_map
        if val_ds and cfg.transformations:
            val_ds.apply_transformations(_val_test_transforms(cfg.transformations, label_map))
        if test_ds and cfg.transformations:
            test_ds.apply_transformations(_val_test_transforms(cfg.transformations, label_map))

    train_ds = AudioDataset(
        train_ds,
        metadata={
            "label_map": label_map,
            "num_labels": num_classes,
            "multihead": multihead_metadata,
        },
        postprocessors=postprocessors,
    )

    if val_ds:
        val_ds = AudioDataset(
            val_ds,
            postprocessors=postprocessors,
            metadata={
                "label_map": label_map,
                "num_labels": num_classes,
            },
        )

    if test_ds:
        test_ds = AudioDataset(
            test_ds,
            postprocessors=postprocessors,
            metadata={
                "label_map": label_map,
                "num_labels": num_classes,
            },
        )

    return train_ds, val_ds, test_ds


# --------------------------------------------------------------------------- #
#  Collater
# --------------------------------------------------------------------------- #
class Collater:
    """
    Combines samples into a batch, ensuring every audio clip has the same
    length (`audio_max_length`) by truncating or zero-padding as needed.

    Supports two-step processing:
    1. First truncate to dataset_audio_max_length_seconds (benchmark constraint)
       if specified
    2. Then pad/truncate to audio_max_length_seconds (model requirement)
    """

    def __init__(
        self,
        audio_max_length_seconds: int,
        sr: int,
        window_selection: str = "random",
        preprocessor: Optional[str] = None,
        device: str = "cpu",
        batch_aug_processor: Optional[AugmentationProcessor] = None,
        num_labels: int = 0,
        dataset_audio_max_length_seconds: Optional[int] = None,
        multihead_sizes: Optional[dict[str, int]] = None,
        target_length_choices: Optional[list[int]] = None,
        scale_batch_with_length: bool = True,
        pseudo_crop_prob: Optional[float] = None,
        pseudo_min_overlap: float = 0.1,
        pseudo_max_extra: int = 4,
    ) -> None:
        # Pseudolabel-guided training crops (BirdCODE events from the multihead_targets
        # transform). ``None`` disables it; otherwise it is the probability that a crop is
        # placed on a detection (the rest are uniform random). Every crop is labelled with
        # the species detected inside it (see ``_pseudo_crop``).
        self.pseudo_crop_prob = pseudo_crop_prob
        self.pseudo_min_overlap = pseudo_min_overlap
        self.pseudo_max_extra = pseudo_max_extra
        # Multi-head training (see avex/data/multihead_targets.py): emit one target per head.
        self.multihead_sizes = multihead_sizes
        # Per-batch random clip length (seconds). With ``scale_batch_with_length`` a batch of
        # longer clips keeps proportionally fewer examples, so audio-seconds per batch (and GPU
        # memory) stay constant.
        self.target_length_choices = list(target_length_choices) if target_length_choices else None
        self.scale_batch_with_length = scale_batch_with_length
        self.audio_max_length_seconds = audio_max_length_seconds
        self.dataset_audio_max_length_seconds = dataset_audio_max_length_seconds
        self.window_selection = window_selection
        self.preprocessor = preprocessor
        self.sr = sr
        self.device = device
        self.batch_aug_processor = batch_aug_processor
        self.num_labels = num_labels

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, Any]:
        # First prepare data with uniform lengths
        audios, masks, labels, text_labels = [], [], [], []
        species_sets: list[list[int]] = []
        crop_events: list[list[tuple[float, float, int]]] = []

        target_seconds = self.audio_max_length_seconds
        if self.target_length_choices:
            target_seconds = random.choice(self.target_length_choices)
            if self.scale_batch_with_length:
                keep = max(2, int(len(batch) * min(self.target_length_choices) / target_seconds))
                batch = batch[:keep]

        for item in batch:
            # Use "audio" key which is the standard in alp_data,
            # fallback to "raw_wav" for compatibility
            audio_key = "audio" if "audio" in item else "raw_wav"
            wav = torch.as_tensor(item[audio_key])  # (T,) or (C, T)

            # Handle rare corrupted audio without crashing
            if torch.isnan(wav).any() or torch.isinf(wav).any():
                logger.warning(f"Corrupted audio detected (NaN/Inf), replacing with zeros. Shape: {wav.shape}")
                wav = torch.zeros_like(wav)

            # Handle multichannel audio by taking mean across channels
            if wav.dim() == 2:  # (C, T) multichannel format
                wav = wav.mean(dim=0)  # Convert to mono by averaging channels

            # Step 1: Apply dataset constraint (benchmark limit) if specified
            if self.dataset_audio_max_length_seconds is not None:
                dataset_max_samples = self.dataset_audio_max_length_seconds * self.sr
                if wav.size(-1) > dataset_max_samples:
                    # Apply dataset constraint truncation with same window
                    # selection strategy
                    wav, _ = pad_or_window(wav, dataset_max_samples, self.window_selection)

            # Pseudolabel-guided crop: choose the window from detections, label it by what
            # was detected inside. The crop then has exactly the target length.
            if self.pseudo_crop_prob is not None:
                wav, species_set, events = self._pseudo_crop(wav, item, target_seconds)
                species_sets.append(species_set)
                crop_events.append(events)

            # Step 2: Apply model requirement (pad/truncate to target length)
            wav, pad_mask = pad_or_window(
                wav,
                target_seconds * self.sr,
                self.window_selection,
            )
            audios.append(wav)
            masks.append(pad_mask)
            # Some pipelines (e.g. CLAP) do not create numeric labels.  Keep the
            # *length* of the labels list aligned with the batch by inserting a
            # dummy placeholder when the key is missing.
            if "label" in item:
                labels.append(item["label"])
            else:
                labels.append(0)  # Placeholder – will turn into dummy tensor later
            if "text_label" in item:
                txt_lbl = item["text_label"]
                if isinstance(txt_lbl, list) and len(txt_lbl) > 0:
                    txt_lbl = random.choice(txt_lbl)
                text_labels.append(txt_lbl)

        # Synthetic scenes: paste detected events of other batch items into this item (see
        # ``_compose_scenes``). ``getattr`` keeps collaters pickled before this existed working.
        if getattr(self, "scene_prob", 0.0) and self.pseudo_crop_prob is not None and audios:
            audios = self._compose_scenes(audios, batch, species_sets, crop_events)

        # Pseudolabelled soundscape windows (see ``_inject_soundscapes``); ``getattr`` as above.
        ss_soft = None
        if getattr(self, "ss_store", None) and getattr(self, "ss_prob", 0.0) and audios:
            audios, ss_soft = self._inject_soundscapes(audios, batch, species_sets, target_seconds)

        # Time-local fine targets (data option ``fine_event_path``); ``getattr`` as above.
        fine_sets = None
        if getattr(self, "fine_event_sets", False) and self.pseudo_crop_prob is not None and species_sets:
            fine_sets = [
                self._fine_crop_set(item, ids, target_seconds) for item, ids in zip(batch, species_sets, strict=False)
            ]

        # ------------------------------------
        # Stack into tensors (audio + mask)
        # ------------------------------------
        audio_tensor = torch.stack(audios)  # [B, T] float32
        mask_tensor = torch.stack(masks)  # [B, T] bool

        # Handle different label formats (int → long, multi-hot → float32)
        if all(isinstance(lbl, (int, np.integer)) for lbl in labels):
            # Convert integer labels to one-hot vectors for classification
            if self.num_labels > 0:
                label_tensor = torch.nn.functional.one_hot(
                    torch.tensor(labels, dtype=torch.long),
                    num_classes=self.num_labels,
                ).float()
            else:
                # For CLAP models without numeric labels, create dummy tensor
                label_tensor = torch.zeros((len(labels), 1), dtype=torch.float32)
        else:
            # For multi-label case, convert lists of class indices to one-hot vectors
            label_tensors = []
            for lbl in labels:
                # Create zero tensor of size num_labels
                if self.num_labels > 0:
                    one_hot = torch.zeros(self.num_labels, dtype=torch.float32)
                    # Convert list of indices to tensor and set 1s at those indices
                    if isinstance(lbl, torch.Tensor):
                        indices = lbl.clone().detach().long()
                    else:
                        indices = torch.tensor(lbl, dtype=torch.long)
                    # Ensure indices are within valid range
                    valid_indices = indices[indices < self.num_labels]
                    if len(valid_indices) > 0:
                        one_hot[valid_indices] = 1.0

                    label_tensors.append(one_hot)
                else:
                    # For CLAP models without numeric labels, create dummy tensor
                    label_tensors.append(torch.zeros(1, dtype=torch.float32))
            label_tensor = torch.stack(label_tensors)

        # Apply batch-level mixup AFTER converting labels to consistent tensors
        if self.batch_aug_processor is not None and audios:
            # Create temporary batch with uniform-sized tensors
            temp_batch = [
                {
                    "audio": audio_tensor[i],  # Use standard "audio" key
                    "label": label_tensor[i],
                    "text_label": text_labels[i] if text_labels else None,
                }
                for i in range(len(audios))
            ]
            # Now mixup can safely operate on same-sized tensors
            mixed_batch = self.batch_aug_processor.apply_batch_augmentations(temp_batch)
            # Extract back to tensors
            audio_tensor = torch.stack([item["audio"] for item in mixed_batch])
            label_tensor = torch.stack([item["label"] for item in mixed_batch])
            text_labels = [item.get("text_label") for item in mixed_batch]

        out = {
            # Keep raw_wav for backward compatibility with models
            "raw_wav": audio_tensor,
            "padding_mask": mask_tensor,
            "label": label_tensor,
            "text_label": text_labels,
        }
        if self.multihead_sizes is not None:
            out.update(self._multihead_targets(batch))
            if self.pseudo_crop_prob is not None:
                width = max([1 + self.pseudo_max_extra] + [len(ids) for ids in species_sets])
                sets = torch.full((len(batch), width), -1, dtype=torch.long)
                for i, ids in enumerate(species_sets):
                    if ids:
                        sets[i, : len(ids)] = torch.tensor(ids[:width], dtype=torch.long)
                out["mh_species_set"] = sets
            if fine_sets is not None:
                width = max([1] + [len(f) for f in fine_sets])
                fsets = torch.full((len(batch), width), -1, dtype=torch.long)
                for i, ids in enumerate(fine_sets):
                    if ids:
                        fsets[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
                out["mh_fine_set"] = fsets
            if ss_soft is not None:
                out["mh_soft"], out["mh_soft_only"] = ss_soft
        return out

    def _inject_soundscapes(
        self,
        audios: list[torch.Tensor],
        batch: list[dict[str, Any]],
        species_sets: list[list[int]],
        target_seconds: int,
    ) -> tuple[list[torch.Tensor], tuple[torch.Tensor, torch.Tensor] | None]:
        """Bring pseudolabelled soundscape windows into the batch (student step of noisy student).

        The store (``scripts/perch2/build_soundscape_pseudolabels.py``) holds 10 s windows of
        unlabelled soundscapes and, per 5 s half, the teacher ensemble's species probabilities.
        With probability ``ss_prob`` an item is
          ``replace`` - swapped for a soundscape window; its own labels are cleared and the
                        teacher probabilities are its (soft) species target;
          ``add``     - mixed with a soundscape window as background at a focal-to-soundscape
                        power ratio drawn from ``ss_snr_db``; its target becomes the element-wise
                        maximum of its own labels and the teacher probabilities.
        Probabilities below ``ss_floor`` are set to 0; with ``ss_hard`` set, probabilities at or
        above it become 1 and the rest 0. Only windows whose highest probability is at least
        ``ss_min_conf`` are used.

        Returns
        -------
        tuple
            The waveforms, and ``(soft, soft_only)``: soft targets (B, C) and a flag (B,) for
            replaced items (None if the batch length is neither 5 s nor 10 s).
        """
        # GCS-backed window stores (meta.json format "pam_gcs_windows_v1", e.g. pseudolabelled PAM soundscapes) are read
        # by avex/data/pam_store.py; NFS stores keep the code below. Any failure of the check keeps the old path.
        try:
            from avex.data import pam_store as _pam_store

            _remote = _pam_store.is_remote_store(self.ss_store)
        except Exception:  # noqa: BLE001
            _remote = False
        if _remote:
            return _pam_store.inject(self, audios, batch, species_sets, target_seconds)
        half = 5 * self.sr
        total = audios[0].size(-1)
        if total not in (half, 2 * half):
            return audios, None
        # ss_store may be one path or a list of paths (e.g. a pseudolabelled pool and a human-labelled one);
        # with a list each injected item draws its store uniformly at random.
        _paths = list(self.ss_store) if isinstance(self.ss_store, (list, tuple)) else [self.ss_store]
        _states = self.__dict__.setdefault("_ss_states", {})
        _path = _paths[random.randrange(len(_paths))] if len(_paths) > 1 else _paths[0]
        st = _states.get(_path)
        if st is None:
            import json as _json
            import os as _os

            root = _os.path.expanduser(_path)
            names = _json.load(open(_os.path.join(root, "meta.json")))["species"]
            index = getattr(self, "ss_species_map", None) or {n: i for i, n in enumerate(names)}
            cols = np.array([index.get(n, -1) for n in names])
            # Keep only the store classes this run has (a BirdCODE store has ~5k classes; a run may have 96).
            mapped = np.flatnonzero(cols >= 0)
            probs = np.load(_os.path.join(root, "probs.npy"), mmap_mode="r")[:, :, mapped].astype(np.float32)
            cols = cols[mapped]
            keep = np.flatnonzero(probs.max(axis=(1, 2)) >= float(getattr(self, "ss_min_conf", 0.0)))
            # ss_pool_frac: use only the first fraction of the pool (windows are ordered by recording, so
            # this is "fewer recordings / sites"): the pool-size axis for scaling experiments.
            frac = float(getattr(self, "ss_pool_frac", 1.0))
            if frac < 1.0:
                keep = keep[keep < int(round(frac * len(probs)))]
            st = _states[_path] = {
                "audio": np.load(_os.path.join(root, "audio.npy"), mmap_mode="r"),
                "probs": probs,
                "cols": cols,
                "keep": keep,
            }
        n_cls = int((self.multihead_sizes or {}).get("species", 0))
        soft = torch.zeros((len(audios), max(n_cls, 1)), dtype=torch.float32)
        only = torch.zeros(len(audios), dtype=torch.bool)
        mode = getattr(self, "ss_mode", "replace")
        floor = float(getattr(self, "ss_floor", 0.1))
        hard = getattr(self, "ss_hard", None)
        lo, hi = getattr(self, "ss_snr_db", (0.0, 15.0))
        out = list(audios)
        for i, wav in enumerate(audios):
            if random.random() >= self.ss_prob or len(st["keep"]) == 0:
                continue
            if len(_paths) > 1:  # other stores are opened on first use; fall back to this one until then
                st = _states.get(_paths[random.randrange(len(_paths))], st)
            j = int(st["keep"][random.randrange(len(st["keep"]))])
            if total == half:
                h = random.randrange(2)
                clip = np.asarray(st["audio"][j, h * half : (h + 1) * half])
                p = st["probs"][j, h]
            else:
                clip = np.asarray(st["audio"][j])
                p = st["probs"][j].max(axis=0)
            clip_t = torch.from_numpy(clip.astype(np.float32) / 32767.0)
            p = np.where(p >= float(hard), 1.0, 0.0) if hard is not None else np.where(p >= floor, p, 0.0)
            ok = st["cols"] >= 0
            soft[i, torch.from_numpy(st["cols"][ok])] = torch.from_numpy(p[ok].astype(np.float32))
            if mode == "add":
                p_sig = float(wav.pow(2).mean())
                p_bed = float(clip_t.pow(2).mean())
                if p_sig <= 1e-10 or p_bed <= 1e-10:
                    soft[i] = 0
                    continue
                snr = 10.0 ** (random.uniform(float(lo), float(hi)) / 10.0)
                out[i] = wav + clip_t * float(np.sqrt(p_sig / (p_bed * snr)))
            else:
                out[i] = clip_t
                only[i] = True
                species_sets[i].clear() if i < len(species_sets) else None
                item = batch[i]
                item["mh_species"], item["mh_lifestage"], item["mh_source"] = -1, -1, -1
                item.pop("mh_nocall", None)
                for k in ("mh_calltype", "mh_audioset", "mh_bg_listed"):
                    if k in item:
                        item[k] = []
        return out, (soft, only)

    def _pseudo_crop(
        self, wav: torch.Tensor, item: dict[str, Any], target_seconds: int
    ) -> tuple[torch.Tensor, list[int]]:
        """Crop a recording using its pseudolabel events and label the crop.

        Crop placement: with probability ``pseudo_crop_prob`` the window is placed (uniformly)
        so that it contains the centre of a random detection of the recording's own species
        (any detection if that species was never detected); otherwise uniformly at random.

        Crop labels:
          * the recording's species is kept if it is detected inside the window, OR if the
            detector never found it anywhere in the recording (species outside the
            detector's vocabulary, e.g. frogs/insects, or a miss) - then the weak
            recording-level label is all we have;
          * it is dropped if it was detected elsewhere in the recording but not in this window;
          * other species detected inside the window are added (up to ``pseudo_max_extra``,
            longest overlap first).
        An empty result means the species heads are masked for this example.

        Returns
        -------
        tuple[torch.Tensor, list[int]]
            The cropped (or untouched, if shorter than the window) waveform and species ids.
        """
        primary = item.get("mh_species", -1)
        primary = -1 if primary is None else int(primary)
        begins = item.get("mh_ev_begin")
        begins = np.asarray(begins if begins is not None else [], dtype=np.float64)
        ends = item.get("mh_ev_end")
        ends = np.asarray(ends if ends is not None else [], dtype=np.float64)
        species = item.get("mh_ev_species")
        species = np.asarray(species if species is not None else [], dtype=np.int64)
        # With crop-on-read the waveform is a window of the recording starting at mh_seg_start.
        seg_start = float(item.get("mh_seg_start") or 0.0)
        if seg_start:
            begins = begins - seg_start
            ends = ends - seg_start

        n = wav.size(-1)
        target_len = target_seconds * self.sr
        start = 0
        if n > target_len:
            start = random.randint(0, n - target_len)
            visible = np.flatnonzero((ends > 0) & (begins < n / self.sr))
            if len(visible) and random.random() < self.pseudo_crop_prob:
                own = visible[species[visible] == primary]
                j = int(random.choice(own if len(own) else visible))
                centre = int((begins[j] + ends[j]) / 2 * self.sr)
                lo = max(0, min(centre - target_len + 1, n - target_len))
                hi = max(lo, min(centre, n - target_len))
                start = random.randint(lo, hi)
            wav = wav[..., start : start + target_len]
        # crop start in recording time (time-local fine targets, ``_fine_crop_set``)
        item["_mh_crop_t0"] = seg_start + start / self.sr

        if len(begins) == 0:
            return wav, ([primary] if primary >= 0 else []), []

        t0 = start / self.sr
        t1 = t0 + target_seconds
        overlap = np.minimum(ends, t1) - np.maximum(begins, t0)
        inside = overlap >= np.minimum(self.pseudo_min_overlap, ends - begins)
        durations: dict[int, float] = {}
        for sp, ov in zip(species[inside].tolist(), overlap[inside].tolist(), strict=True):
            durations[sp] = durations.get(sp, 0.0) + ov
        out: list[int] = []
        if primary >= 0 and (primary in durations or not bool((species == primary).any())):
            out.append(primary)
        extras = sorted((sp for sp in durations if sp != primary), key=lambda sp: -durations[sp])
        # Events inside the crop, in crop time (used to cut snippets for synthetic scenes).
        events = [
            (max(0.0, float(b - t0)), min(float(target_seconds), float(e - t0)), int(sp))
            for b, e, sp in zip(begins[inside].tolist(), ends[inside].tolist(), species[inside].tolist(), strict=True)
        ]
        return wav, out + extras[: self.pseudo_max_extra], events

    def _fine_crop_set(self, item: dict[str, Any], species_set: list[int], target_seconds: int) -> list[int]:
        """Fine classes of a pseudolabel-guided crop (time-local fine targets).

        The crop gets the fine classes of the labelled events (``mh_fev_*``) that overlap it,
        longest overlap first (at most ``1 + pseudo_max_extra``). Without such an event it falls
        back to the recording-level ``mh_fine``. Nothing (masked) when the crop lost the
        recording's species (detected elsewhere but not in the crop, no-call, replaced item).

        Returns
        -------
        list[int]
            Fine class ids (empty = no fine target).
        """
        primary = item.get("mh_species", -1)
        primary = -1 if primary is None else int(primary)
        if primary < 0 or primary not in species_set:
            return []
        begins = item.get("mh_fev_begin")
        if begins is not None and len(begins):
            t0 = item.get("_mh_crop_t0")
            t0 = float(item.get("mh_seg_start") or 0.0) if t0 is None else float(t0)
            t1 = t0 + target_seconds
            b = np.asarray(begins, dtype=np.float64)
            e = np.asarray(item.get("mh_fev_end"), dtype=np.float64)
            f = np.asarray(item.get("mh_fev_fine"), dtype=np.int64)
            overlap = np.minimum(e, t1) - np.maximum(b, t0)
            inside = overlap >= np.minimum(self.pseudo_min_overlap, e - b)
            if inside.any():
                dur: dict[int, float] = {}
                for c, o in zip(f[inside].tolist(), overlap[inside].tolist(), strict=True):
                    dur[c] = dur.get(c, 0.0) + o
                return sorted(dur, key=lambda c: -dur[c])[: 1 + self.pseudo_max_extra]
        fine = item.get("mh_fine", -1)
        return [int(fine)] if fine is not None and int(fine) >= 0 else []

    def _compose_scenes(
        self,
        audios: list[torch.Tensor],
        batch: list[dict[str, Any]],
        species_sets: list[list[int]],
        crop_events: list[list[tuple[float, float, int]]],
    ) -> list[torch.Tensor]:
        """Paste detected events from other batch items into an item ("synthetic scene").

        With probability ``scene_prob`` an item receives 1..``scene_max_events`` snippets. A
        snippet is one detected event of another item (plus ``scene_pad`` seconds either side,
        10 ms fades), placed at a random offset and scaled to an event-to-bed RMS ratio drawn
        from ``scene_snr_db``. The item's species set gains every species detected inside the
        snippet, so the pasted events are strongly labelled. Unlike mixup, only the event is
        added, not the donor's whole 5-10 s of background.

        Items whose own label is uncertain (empty species set) are left alone, except pure
        background ("no-call") items: those become scenes on a noise bed and lose the no-call flag.

        Returns
        -------
        list[torch.Tensor]
            The (possibly composed) waveforms; ``species_sets`` is updated in place.
        """
        donors = [i for i, ev in enumerate(crop_events) if ev]
        if not donors:
            return audios
        prob = float(self.scene_prob)
        max_events = int(getattr(self, "scene_max_events", 2))
        snr_lo, snr_hi = getattr(self, "scene_snr_db", (0.0, 15.0))
        pad = float(getattr(self, "scene_pad", 0.2))
        fade = int(0.01 * self.sr)
        out = list(audios)
        for i, bed in enumerate(audios):
            is_nocall = bool(batch[i].get("mh_nocall"))
            if random.random() >= prob or (not species_sets[i] and not is_nocall):
                continue
            total = bed.size(-1)
            bed_rms = float(bed.pow(2).mean().sqrt().clamp_min(1e-4))
            scene = bed.clone()
            pasted = False
            for _ in range(random.randint(1, max_events)):
                j = random.choice(donors)
                if j == i:
                    continue
                b, e, _ = random.choice(crop_events[j])
                s0, s1 = max(0, int((b - pad) * self.sr)), min(audios[j].size(-1), int((e + pad) * self.sr))
                if s1 - s0 < 4 * fade:
                    continue
                snip = audios[j][s0:s1].clone()
                ramp = torch.linspace(0.0, 1.0, fade)
                snip[:fade] *= ramp
                snip[-fade:] *= ramp.flip(0)
                snip_rms = float(snip.pow(2).mean().sqrt().clamp_min(1e-5))
                gain = bed_rms * 10.0 ** (random.uniform(snr_lo, snr_hi) / 20.0) / snip_rms
                offset = random.randint(0, max(0, total - snip.numel()))
                scene[offset : offset + snip.numel()] += snip[: total - offset] * gain
                # every species the detector found inside the snippet
                w0, w1 = s0 / self.sr, s1 / self.sr
                for eb, ee, sp in crop_events[j]:
                    if min(ee, w1) - max(eb, w0) >= min(self.pseudo_min_overlap, ee - eb) and sp not in species_sets[i]:
                        species_sets[i].append(sp)
                pasted = True
            if pasted:
                out[i] = scene
                if is_nocall:
                    batch[i]["mh_nocall"] = 0
        return out

    def _multihead_targets(self, batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        """Collate the ``mh_*`` columns written by the ``multihead_targets`` transform.

        Returns
        -------
        dict[str, torch.Tensor]
            ``mh_species`` / ``mh_lifestage`` / ``mh_source``: long (B,), ``-1`` = no label.
            ``mh_audioset`` / ``mh_calltype``: float multi-hot (B, C), all-zero row = no label.
        """

        def _scalar(key: str) -> torch.Tensor:
            vals = [item.get(key, -1) for item in batch]
            return torch.tensor([-1 if v is None else int(v) for v in vals], dtype=torch.long)

        def _multihot(key: str, size: int) -> torch.Tensor:
            mh = torch.zeros((len(batch), max(size, 1)), dtype=torch.float32)
            for i, item in enumerate(batch):
                ids = item.get(key)
                if ids is None:
                    continue
                ids = [int(j) for j in list(ids) if 0 <= int(j) < size]
                if ids:
                    mh[i, ids] = 1.0
            return mh

        sizes = self.multihead_sizes or {}
        extra = {}
        if any(item.get("mh_nocall") for item in batch):
            extra["mh_nocall"] = torch.tensor([bool(item.get("mh_nocall")) for item in batch], dtype=torch.bool)
        # Recordist-listed background species (recording-level, no timestamps), as a multi-hot
        # over the species classes; only emitted when the run uses it (bg_listed mode).
        if sizes.get("fine"):
            extra["mh_fine"] = _scalar("mh_fine")
        if getattr(self, "emit_bg_listed", False):
            extra["mh_bg_listed"] = _multihot("mh_bg_listed", sizes.get("species", 0))
        return extra | {
            "mh_species": _scalar("mh_species"),
            "mh_lifestage": _scalar("mh_lifestage"),
            "mh_source": _scalar("mh_source"),
            "mh_audioset": _multihot("mh_audioset", sizes.get("audioset", 0)),
            "mh_calltype": _multihot("mh_calltype", sizes.get("calltype", 0)),
        }


# --------------------------------------------------------------------------- #
#  Shared-memory-free batch transport
# --------------------------------------------------------------------------- #
class NumpyTransport:
    """Wrap a collate function so batches cross the worker->trainer pipe as NumPy arrays.

    Torch tensors returned by DataLoader workers travel through POSIX shared memory
    (``/dev/shm``). On the Slurm nodes ``/dev/shm`` files of a user are removed whenever one
    of that user's other jobs ends on the same node (systemd ``RemoveIPC``), which kills
    concurrently running jobs with "could not unlink the shared memory file". NumPy arrays are
    pickled through the pipe instead. The waveform is sent as int16 (half the bytes; the
    sources are 16-bit PCM) and restored by ``batch_to_torch``.
    """

    def __init__(self, collate_fn: Callable) -> None:
        self.collate_fn = collate_fn

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, Any]:
        out = self.collate_fn(batch)
        for key, value in list(out.items()):
            if isinstance(value, torch.Tensor):
                if key == "raw_wav":
                    out[key] = (value.clamp(-1.0, 1.0) * 32767.0).round().to(torch.int16).numpy()
                else:
                    out[key] = value.numpy()
        return out


class _FileArray:
    """Handle to an array a worker wrote to a node-local file (see ``FileTransport``).

    ``pin_memory`` is what the DataLoader's background thread calls on every batch element, so
    the file is read (and deleted) off the training thread.
    """

    def __init__(self, path: str, dtype: str, shape: tuple[int, ...]) -> None:
        self.path, self.dtype, self.shape = path, dtype, shape

    def load(self) -> np.ndarray:
        import os

        arr = np.fromfile(self.path, dtype=self.dtype).reshape(self.shape)
        try:
            os.unlink(self.path)
        except OSError:
            pass
        return arr

    def pin_memory(self, *args: Any, **kwargs: Any) -> np.ndarray:  # noqa: ANN401, ARG002
        return self.load()


class FileTransport(NumpyTransport):
    """Like ``NumpyTransport``, but the waveform travels through a node-local file.

    Pickling ~80 MB per batch through the worker pipe caps a loader at ~3.5 batches/s. Writing
    the int16 waveform to a file under ``directory`` (page cache; deleted as soon as it is
    read) and sending only its path is two memory copies instead of four or more, and - unlike
    ``/dev/shm`` tensors - is not touched by systemd's per-user IPC cleanup.
    """

    def __init__(self, collate_fn: Callable, directory: str) -> None:
        super().__init__(collate_fn)
        self.directory = directory
        self._count = 0

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, Any]:
        import os

        out = super().__call__(batch)
        wav = out.get("raw_wav")
        if isinstance(wav, np.ndarray):
            if self._count == 0:
                os.makedirs(self.directory, exist_ok=True)
            self._count += 1
            path = os.path.join(self.directory, f"{os.getpid()}_{self._count}.bin")
            wav.tofile(path)
            out["raw_wav"] = _FileArray(path, str(wav.dtype), tuple(wav.shape))
        return out


def batch_to_torch(batch: dict[str, Any], device: torch.device | str | None = None) -> dict[str, Any]:
    """Undo ``NumpyTransport``: NumPy arrays back to tensors (int16 audio back to float).

    With ``device`` the tensors are moved there first and the int16 -> float conversion runs on
    that device (cheaper than converting 80+ MB per batch on the CPU in the training thread).

    Returns
    -------
    dict[str, Any]
        The batch with tensors; batches that already hold tensors are only moved.
    """
    out = {}
    for key, value in batch.items():
        if isinstance(value, _FileArray):
            value = value.load()
        if isinstance(value, np.ndarray):
            value = torch.from_numpy(value)
        if isinstance(value, torch.Tensor):
            if device is not None:
                value = value.to(device, non_blocking=True)
            if key == "raw_wav" and value.dtype == torch.int16:
                value = value.float() / 32767.0
        out[key] = value
    return out


# --------------------------------------------------------------------------- #
#  Data-loader helpers
# --------------------------------------------------------------------------- #
def worker_init_fn(worker_id: int) -> None:
    """Initialize a DataLoader worker (seeding for reproducibility)."""
    import random

    import numpy as np
    import torch

    # Get the seed that PyTorch already set for this worker
    worker_seed = torch.initial_seed() % 2**32

    # Seed other libraries to ensure reproducibility
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def _load_noise_pool(noise_dirs: list[str], cache_path: str | None, max_per_dir: int = 10000) -> list[str]:
    """List the WAV files of the noise directories (at most ``max_per_dir`` each), with a JSON cache.

    Returns
    -------
    list[str]
        Full ``gs://`` (or local) paths.
    """
    import json
    import os

    from alp_data.io import filesystem_from_path

    key = sorted(str(d).rstrip("/") for d in noise_dirs)
    if cache_path and os.path.exists(cache_path):
        with open(cache_path) as fh:
            cached = json.load(fh)
        if cached.get("dirs") == key:
            return cached["files"]
    files: list[str] = []
    for d in key:
        proto = d.split("://", 1)[0] + "://" if "://" in d else ""
        fs = filesystem_from_path(d)
        found = sorted(str(m) for m in fs.glob(f"{d}/*.wav"))
        if not found:  # some pools keep their clips in sub-folders
            found = sorted(str(m) for m in fs.glob(f"{d}/**/*.wav"))
        rng = random.Random(0)
        if len(found) > max_per_dir:
            found = rng.sample(found, max_per_dir)
        files += [m if (not proto or m.startswith(proto)) else proto + m.lstrip("/") for m in found]
        logger.info("Noise dir %s: %d files", d, len(found))
    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        tmp = f"{cache_path}.{os.getpid()}.tmp"
        with open(tmp, "w") as fh:
            json.dump({"dirs": key, "files": files}, fh)
        os.replace(tmp, cache_path)
    return files


# --------------------------------------------------------------------------- #
#  Main builder
# --------------------------------------------------------------------------- #
def build_dataloaders(
    cfg: RunConfig,
    *,
    data_config: DatasetCollectionConfig | None = None,
    device: str = "cpu",
    task_type: str | None = None,
    dataset_audio_max_length_seconds: Optional[int] = None,
    enable_eval_augmentations: bool = False,
    is_evaluation_context: bool = False,
    worker_timeout: int = 0,
) -> Tuple[DataLoader, DataLoader, Optional[DataLoader]]:
    """Create train/val/(optional) test :pyclass:`torch.utils.data.DataLoader`s.

    Parameters
    ----------
    cfg : RunConfig
        The run configuration containing dataset and model specifications.

    data_config : DatasetConfig | None, optional
        If provided, overrides the dataset configuration in `cfg`. If `None`, uses
        the dataset configuration specified in `cfg.dataset_config`.

    device : str, optional
        The device to use for the DataLoader workers. Defaults to "cpu". If set to

    task_type : str | None, optional
        The task type ("detection", "classification", etc.). If provided, allows
        single-class datasets for detection tasks. Defaults to None.

    dataset_audio_max_length_seconds : Optional[int], optional
        Maximum audio length in seconds to use from the source audio before
        applying model target length. This represents benchmark constraints.
        If None, no dataset-level constraint is applied. Defaults to None.

    enable_eval_augmentations : bool, optional
        Whether to enable augmentations during evaluation. Defaults to False.
        This is needed for BirdSet linear probing where train/test are different
        datasets.

    is_evaluation_context : bool, optional
        Whether we're in evaluation context (run_evaluate.py) vs training context
        (run_train.py). In evaluation context, augmentations are disabled by default
        for train/val unless enable_eval_augmentations=True. Defaults to False.

    worker_timeout : int, optional
        Timeout in seconds for DataLoader workers (maps to PyTorch DataLoader
        ``timeout``). 0 means no timeout. Defaults to 0.

    Returns
    -------
    tuple[DataLoader, DataLoader, DataLoader | None]
        ``(train_dl, val_dl, test_dl)`` where *test_dl* may be ``None`` if the
        dataset bundle does not include a test split.

    Raises
    ------
    ValueError
        If the dataset does not have more than one label for classification tasks.
    """

    # CUDA requires "spawn" start method; safe on CPU too - do earlier
    # if device != "cpu":
    #     multiprocessing.set_start_method("spawn", force=True)

    postprocessors: list[Any] = []
    aug_processor: Optional[AugmentationProcessor] = None
    if cfg.augmentations:
        aug_device = "cpu"  # DataLoader workers run on CPU
        aug_processor = AugmentationProcessor(cfg.augmentations, cfg.sr, aug_device)
        postprocessors.append(make_item_postprocessor(aug_processor))

    # Build datasets from the configuration
    if data_config is None:
        data_config = cfg.dataset_config

    ds_train, ds_val, ds_test = _build_datasets(data_config, postprocessors=postprocessors, label_type=cfg.label_type)

    num_labels = ds_train.metadata.get("num_labels", 0)

    # Allow single-class datasets for detection tasks, but require multiple
    # classes for classification
    if cfg.label_type == "supervised":
        if task_type == "detection":
            # For detection tasks, we need at least 1 class
            # (binary detection: present/absent)
            if num_labels < 1:
                raise ValueError("Detection tasks must have at least one label.")
        else:
            # For classification tasks (or unknown task types), require multiple classes
            if num_labels <= 1:
                raise ValueError("Dataset must have more than one label for classification tasks.")
    # For CLAP/CLIP models (label_type="text"), numeric labels are not required

    logger.info(f"Train data size : {len(ds_train)} samples")
    logger.info(f"Validation data size : {len(ds_val)} samples")
    if ds_test is not None:
        logger.info(f"Test data size : {len(ds_test)} samples")

    # Create samplers for distributed training
    train_sampler = None
    val_sampler = None
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        train_sampler = DistributedSampler(ds_train)
        val_sampler = DistributedSampler(ds_val, shuffle=False)

    # ------------------------------------------------------------------ #
    # Collaters
    # ------------------------------------------------------------------ #

    # Determine augmentation strategy based on context
    if is_evaluation_context:
        # Evaluation context (run_evaluate.py):
        # - Default: no augmentations for train/val
        # - BirdSet: augmentations for train/val (enable_eval_augmentations=True)
        train_aug_processor = aug_processor if enable_eval_augmentations else None
        eval_aug_processor = aug_processor if enable_eval_augmentations else None
    else:
        # Training context (run_train.py):
        # - Train: augmentations enabled (standard training behavior)
        # - Val: no augmentations (standard validation behavior)
        train_aug_processor = aug_processor
        eval_aug_processor = None

    # Test augmentations are ALWAYS off, regardless of context or dataset type
    test_aug_processor = None

    # Multi-head training: per-head targets instead of a dense species one-hot, and an
    # optional per-batch random clip length for the TRAIN collater only
    # (audio_config.extra_config: train_target_length_choices / scale_batch_with_length).
    multihead_meta = ds_train.metadata.get("multihead")
    multihead_sizes = multihead_meta["head_sizes"] if multihead_meta else None
    if multihead_meta and not is_evaluation_context:
        for ds_tolerant in (ds_train, ds_val):
            if ds_tolerant is not None:
                ds_tolerant.skip_bad_items = True
    if multihead_sizes is not None:
        num_labels = 0
    audio_extra = cfg.model_spec.audio_config.extra_config or {}

    # Faster fetching (audio_config.extra_config): a thread pool inside every worker and a lean
    # pooled-HTTPS GCS reader. Applied to train and val datasets in training runs only.
    if not is_evaluation_context and (audio_extra.get("fetch_threads") or audio_extra.get("fast_gcs_reader")):
        for ds_fast in (ds_train, ds_val):
            if ds_fast is not None:
                ds_fast.fetch_threads = int(audio_extra.get("fetch_threads", 0))
                ds_fast.fast_gcs_reader = bool(audio_extra.get("fast_gcs_reader", False))
        logger.info(
            "Fast fetch: %s threads per worker, lean GCS reader: %s",
            audio_extra.get("fetch_threads", 0),
            bool(audio_extra.get("fast_gcs_reader", False)),
        )

    # Background-noise pool mixed into TRAIN items (audio_config.extra_config: noise_dirs,
    # noise_prob, noise_snr_db, noise_list_cache). The file listing is cached as JSON.
    if audio_extra.get("noise_dirs") and not is_evaluation_context:
        ds_train.noise_pool = _load_noise_pool(audio_extra["noise_dirs"], audio_extra.get("noise_list_cache"))
        # noise_max_files: use only a fixed random subset of the pool (scale experiments).
        if audio_extra.get("noise_max_files"):
            pool = sorted(ds_train.noise_pool)
            random.Random(int(audio_extra.get("noise_subset_seed", 0))).shuffle(pool)
            ds_train.noise_pool = pool[: int(audio_extra["noise_max_files"])]
        ds_train.noise_prob = float(audio_extra.get("noise_prob", 0.5))
        ds_train.noise_snr_db = tuple(audio_extra.get("noise_snr_db", (-5.0, 20.0)))
        ds_train.nocall_prob = float(audio_extra.get("nocall_prob", 0.0))
        logger.info(
            "Background noise: %d files from %d dirs, p=%.2f, SNR %s dB",
            len(ds_train.noise_pool),
            len(audio_extra["noise_dirs"]),
            ds_train.noise_prob,
            ds_train.noise_snr_db,
        )

    # Adaptive sampling of poorly learned species (TRAIN only): adapt_prob / adapt_gamma.
    if audio_extra.get("adapt_prob") and not is_evaluation_context and multihead_meta:
        import os as _os

        _dir = (
            f"/scratch/{_os.environ.get('USER', 'user')}/avex_batches/{_os.environ.get('SLURM_JOB_ID', _os.getpid())}"
        )
        _os.makedirs(_dir, exist_ok=True)
        _frame = ds_train.ds._data._df
        ds_train.adapt_species = np.asarray(_frame["mh_species"].to_list(), dtype=np.int64)
        ds_train.adapt_prob = float(audio_extra["adapt_prob"])
        ds_train.adapt_gamma = float(audio_extra.get("adapt_gamma", 1.0))
        ds_train.adapt_file = f"{_dir}/adapt.npy"
        _os.environ["AVEX_ADAPT_FILE"] = ds_train.adapt_file
        logger.info(
            "Adaptive species sampling: p=%.2f gamma=%.1f file=%s",
            ds_train.adapt_prob,
            ds_train.adapt_gamma,
            ds_train.adapt_file,
        )

    if audio_extra.get("train_repeats") and not is_evaluation_context:
        ds_train.repeat = int(audio_extra["train_repeats"])
        logger.info("Train dataset repeated x%d per loader epoch (%d items)", ds_train.repeat, len(ds_train))
        # The DistributedSampler above fixed its size from the un-repeated length; rebuild it for the repeated one
        # (otherwise DDP fails with "Number of indices ... does not match total_size ...").
        if train_sampler is not None:
            train_sampler = DistributedSampler(ds_train)

    # Crop-on-read for the TRAIN dataset (audio_config.extra_config.read_segment_seconds):
    # read one window per recording instead of the whole file.
    if audio_extra.get("read_segment_seconds") and not is_evaluation_context:
        ds_train.segment_seconds = float(audio_extra["read_segment_seconds"])
        ds_train.segment_method = audio_extra.get("read_segment_method", "sfseek")
        if multihead_meta and multihead_meta.get("has_pseudolabels"):
            ds_train.pseudo_crop_prob = audio_extra.get("pseudo_crop_prob", 0.75)
        logger.info(
            "Crop-on-read enabled: %.1f s windows via %s (pseudolabel-guided: %s)",
            ds_train.segment_seconds,
            ds_train.segment_method,
            getattr(ds_train, "pseudo_crop_prob", None),
        )

    collate_fn_train = Collater(
        audio_max_length_seconds=cfg.model_spec.audio_config.target_length_seconds,
        sr=cfg.model_spec.audio_config.sample_rate,
        window_selection=cfg.model_spec.audio_config.window_selection,
        device=device,
        batch_aug_processor=train_aug_processor,
        num_labels=num_labels,
        dataset_audio_max_length_seconds=dataset_audio_max_length_seconds,
        multihead_sizes=multihead_sizes,
        target_length_choices=audio_extra.get("train_target_length_choices"),
        scale_batch_with_length=audio_extra.get("scale_batch_with_length", True),
        # Pseudolabel-guided crops: TRAIN only, and only if the data config joined events.
        pseudo_crop_prob=(
            audio_extra.get("pseudo_crop_prob", 0.75)
            if (multihead_meta and multihead_meta.get("has_pseudolabels"))
            else None
        ),
        pseudo_min_overlap=audio_extra.get("pseudo_min_overlap", 0.1),
        pseudo_max_extra=audio_extra.get("pseudo_max_extra", 4),
    )
    # Synthetic scenes (TRAIN only): scene_prob / scene_max_events / scene_snr_db / scene_pad.
    collate_fn_train.scene_prob = float(audio_extra.get("scene_prob", 0.0))
    collate_fn_train.scene_max_events = int(audio_extra.get("scene_max_events", 2))
    collate_fn_train.scene_snr_db = tuple(audio_extra.get("scene_snr_db", (0.0, 15.0)))
    collate_fn_train.scene_pad = float(audio_extra.get("scene_pad", 0.2))
    # Pseudolabelled soundscapes (TRAIN only): ss_store / ss_prob / ss_mode / ss_floor / ss_hard /
    # ss_min_conf / ss_snr_db (see Collater._inject_soundscapes).
    if audio_extra.get("ss_store") and multihead_meta:
        _ss = audio_extra["ss_store"]
        collate_fn_train.ss_store = [str(x) for x in _ss] if isinstance(_ss, (list, tuple)) else str(_ss)
        collate_fn_train.ss_prob = float(audio_extra.get("ss_prob", 0.25))
        collate_fn_train.ss_mode = str(audio_extra.get("ss_mode", "replace"))
        collate_fn_train.ss_floor = float(audio_extra.get("ss_floor", 0.1))
        collate_fn_train.ss_hard = audio_extra.get("ss_hard")
        collate_fn_train.ss_min_conf = float(audio_extra.get("ss_min_conf", 0.0))
        collate_fn_train.ss_pool_frac = float(audio_extra.get("ss_pool_frac", 1.0))
        collate_fn_train.ss_snr_db = tuple(audio_extra.get("ss_snr_db", (0.0, 15.0)))
        collate_fn_train.ss_species_map = dict((multihead_meta.get("label_maps") or {}).get("species") or {})
        logger.info(
            "Pseudolabelled soundscapes: %s p=%.2f mode=%s",
            collate_fn_train.ss_store,
            collate_fn_train.ss_prob,
            collate_fn_train.ss_mode,
        )
    # Recordist-listed background species are only collated when the loss uses them.
    _mh_cfg = (cfg.model_spec.extra_config or {}).get("multihead") or {}
    collate_fn_train.emit_bg_listed = ((_mh_cfg.get("bg_listed") or {}).get("mode", "none")) != "none"
    # Time-local fine targets: on when the data config joined labelled fine events (fine_event_path).
    collate_fn_train.fine_event_sets = bool(multihead_meta and multihead_meta.get("has_fine_events"))
    collate_fn_eval = Collater(
        audio_max_length_seconds=cfg.model_spec.audio_config.target_length_seconds,
        sr=cfg.model_spec.audio_config.sample_rate,
        window_selection=cfg.model_spec.audio_config.window_selection,
        device=device,
        batch_aug_processor=eval_aug_processor,
        num_labels=num_labels,
        dataset_audio_max_length_seconds=dataset_audio_max_length_seconds,
        multihead_sizes=multihead_sizes,
    )
    collate_fn_test = Collater(
        audio_max_length_seconds=cfg.model_spec.audio_config.target_length_seconds,
        sr=cfg.model_spec.audio_config.sample_rate,
        window_selection=cfg.model_spec.audio_config.window_selection,
        device=device,
        batch_aug_processor=test_aug_processor,  # ALWAYS None
        num_labels=num_labels,
        dataset_audio_max_length_seconds=dataset_audio_max_length_seconds,
        multihead_sizes=multihead_sizes,
    )

    # Optional shared-memory-free transport (audio_config.extra_config.numpy_transport).
    # ``batch_transport: file`` additionally sends the waveform through node-local files (faster).
    numpy_transport = bool(audio_extra.get("numpy_transport", False)) and not is_evaluation_context
    batch_transport = audio_extra.get("batch_transport", "pipe") if numpy_transport else "shm"
    if numpy_transport and batch_transport == "file":
        import os

        batch_dir = os.path.join(
            audio_extra.get("batch_transport_dir") or f"/scratch/{os.environ.get('USER', 'user')}/avex_batches",
            os.environ.get("SLURM_JOB_ID", str(os.getpid())),
        )
        collate_fn_train = FileTransport(collate_fn_train, os.path.join(batch_dir, "train"))
        collate_fn_eval = FileTransport(collate_fn_eval, os.path.join(batch_dir, "val"))
        logger.info("File batch transport enabled (waveforms via %s; no /dev/shm tensors)", batch_dir)
    elif numpy_transport:
        collate_fn_train = NumpyTransport(collate_fn_train)
        collate_fn_eval = NumpyTransport(collate_fn_eval)
        logger.info("NumPy batch transport enabled (no /dev/shm tensors between workers and trainer)")

    # ------------------------------------------------------------------ #
    # DataLoaders with proper seeding
    # ------------------------------------------------------------------ #
    # Create generator for reproducible worker seeding
    g = torch.Generator()
    g.manual_seed(cfg.seed)

    # Force "spawn" start method even if the global context is already locked.
    # torch forbids passing a multiprocessing_context when num_workers == 0, so gate it.
    # ``mp_start_method: forkserver`` (audio_config.extra_config) preloads this module once in a
    # fork server, so each worker starts in milliseconds instead of re-importing everything
    # (~6 s per worker with "spawn": 4+ minutes for 22 train + 22 val workers).
    start_method = audio_extra.get("mp_start_method", "spawn")
    ctx = multiprocessing.get_context(start_method) if cfg.num_workers > 0 else None
    if ctx is not None and start_method == "forkserver":
        ctx.set_forkserver_preload(["avex.data.dataset"])
    val_workers = int(audio_extra.get("val_num_workers", cfg.num_workers)) if cfg.num_workers > 0 else 0
    val_drop_last = bool(audio_extra.get("val_drop_last", True))

    # PyTorch raises ValueError if timeout > 0 while num_workers == 0.
    effective_timeout = worker_timeout if cfg.num_workers > 0 else 0

    train_dl = DataLoader(
        ds_train,
        batch_size=cfg.training_params.batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=cfg.num_workers,
        collate_fn=collate_fn_train,
        pin_memory=(device != "cpu"),  # its thread also receives NumPy batches in the background
        worker_init_fn=worker_init_fn,
        generator=g,
        multiprocessing_context=ctx,
        persistent_workers=(cfg.num_workers > 0),
        drop_last=True,
        timeout=effective_timeout,
    )
    val_dl = DataLoader(
        ds_val,
        batch_size=cfg.training_params.batch_size,
        shuffle=False,
        sampler=val_sampler,
        num_workers=val_workers,
        collate_fn=collate_fn_eval,
        pin_memory=(device != "cpu"),  # its thread also receives NumPy batches in the background
        worker_init_fn=worker_init_fn,
        generator=g,
        multiprocessing_context=(ctx if val_workers > 0 else None),
        drop_last=val_drop_last,
        persistent_workers=(val_workers > 0),
        timeout=(effective_timeout if val_workers > 0 else 0),
    )
    if ds_test is not None:
        test_dl = DataLoader(
            ds_test,
            batch_size=cfg.training_params.batch_size,
            shuffle=False,
            num_workers=cfg.num_workers,
            collate_fn=collate_fn_test,  # test collater (NEVER has augmentations)
            pin_memory=(device != "cpu"),
            worker_init_fn=worker_init_fn,
            generator=g,
            multiprocessing_context=ctx,
            timeout=effective_timeout,
        )
    else:
        test_dl = None

    return train_dl, val_dl, test_dl
