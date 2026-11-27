# ruff: noqa: ANN001, ANN201, B007, B023, E501
"""Benchmark audio read strategies for training crops, on alp-data branch david-nlm-alp.

For random rows of each training dataset it times, single-threaded:
  A. full   : read_audio(path)                      (what training does today, then crops)
  B. ffmpeg : get_audio_info + read_audio(path, t0, t0+10)   (branch: ffmpeg HTTP range read)
  C. sfseek : soundfile over an fsspec handle with a small block cache: header, seek, read 10 s
It also checks that each dataset loads with the expected row count on this alp-data install.
"""

from __future__ import annotations

import importlib
import os
import random
import statistics as st
import sys
import time

import alp_data
import numpy as np
import soundfile as sf
from alp_data.dataset import DatasetConfig, dataset_from_config
from alp_data.io import anypath, filesystem_from_path, read_audio
from alp_data.io.read_utils import get_audio_info

import avex.data.observation_org_dataset  # noqa: F401

print("alp_data", alp_data.__version__ if hasattr(alp_data, "__version__") else "?", alp_data.__file__)
print("ALP_DATA_XC_INAT_VERSION =", os.environ.get("ALP_DATA_XC_INAT_VERSION"))

SPECS = [
    (
        "xeno-canto",
        {"dataset_name": "xeno-canto", "split": "train", "version": "0.2.0", "sample_rate": 32000},
        587628,
        "xeno_canto",
    ),
    (
        "inaturalist",
        {"dataset_name": "inaturalist", "split": "train", "version": "0.2.0", "sample_rate": 32000},
        699217,
        "inaturalist",
    ),
    (
        "animal-sound-archive",
        {"dataset_name": "animal-sound-archive", "split": "train", "sample_rate": 32000},
        42768,
        "animal_sound_archive",
    ),
    (
        "audioset",
        {"dataset_name": "audioset", "split": "train", "version": "0.2.0", "sample_rate": 32000},
        1738657,
        "audioset",
    ),
    ("observation_org", {"dataset_name": "observation_org", "split": "train", "sample_rate": 32000}, 2412, None),
]
N = int(sys.argv[1]) if len(sys.argv) > 1 else 60
SEG = 10.0
random.seed(0)


def sf_segment(path, seg_seconds: float) -> tuple[np.ndarray, int, float]:
    """Read a random ``seg_seconds`` window with soundfile over a range-request file handle.

    Returns
    -------
    tuple[np.ndarray, int, float]
        Audio, sample rate and the file duration in seconds.
    """
    fs = filesystem_from_path(path)
    with fs.open(str(path), "rb", block_size=2**18, cache_type="readahead") as f, sf.SoundFile(f) as snd:
        sr, frames = snd.samplerate, snd.frames
        want = int(seg_seconds * sr)
        start = random.randint(0, max(0, frames - want))
        snd.seek(start)
        audio = snd.read(min(want, frames), dtype="float32", always_2d=False)
    return audio, sr, frames / sr


def pct(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


summary = []
for name, spec, expected_rows, module in SPECS:
    print("=" * 90)
    try:
        ds, _ = dataset_from_config(DatasetConfig(**spec))
    except Exception as exc:  # noqa: BLE001
        print(name, "FAILED TO LOAD:", repr(exc))
        continue
    cols = list(ds._data.columns)
    print(
        f"{name}: class={type(ds).__module__}.{type(ds).__name__} rows={len(ds)} expected={expected_rows} "
        f"{'OK' if len(ds) == expected_rows else 'MISMATCH'}"
    )
    print(
        "   has columns:",
        {
            c: (c in cols)
            for c in [
                "32khz_path",
                "canonical_name",
                "behavior",
                "lifeStage",
                "xc_id",
                "originals_path",
                "labels",
                "soundType",
            ]
        },
    )

    # Capture the resolved audio path of random rows by intercepting the module's read_audio.
    mod = importlib.import_module(type(ds).__module__)
    captured: list = []

    def fake(path, *a, **k):  # noqa: ANN001, ANN002, ANN003, ANN202
        captured.append(path)
        return np.zeros(8, dtype=np.float32), 32000

    orig = mod.read_audio
    mod.read_audio = fake
    for i in random.sample(range(len(ds)), N):
        try:
            ds[i]
        except Exception as exc:  # noqa: BLE001
            print("   row error:", repr(exc)[:120])
    mod.read_audio = orig
    paths = [anypath(p) for p in captured]
    print("   example path:", paths[0] if paths else None)

    t_full, t_ff, t_sf, durs, errs = [], [], [], [], {"full": 0, "ffmpeg": 0, "sfseek": 0}
    for p in paths:
        try:
            t = time.perf_counter()
            a, sr = read_audio(p)
            t_full.append(time.perf_counter() - t)
            dur = len(a) / sr
            durs.append(dur)
        except Exception as exc:  # noqa: BLE001
            errs["full"] += 1
            print("   full error:", repr(exc)[:150])
            continue
        try:
            t = time.perf_counter()
            info = get_audio_info(p)
            s0 = random.uniform(0, max(0.0, info["duration"] - SEG))
            a2, _ = read_audio(p, start_time=s0, end_time=min(info["duration"], s0 + SEG))
            t_ff.append(time.perf_counter() - t)
        except Exception as exc:  # noqa: BLE001
            errs["ffmpeg"] += 1
            print("   ffmpeg error:", repr(exc)[:150])
        try:
            t = time.perf_counter()
            a3, _, _ = sf_segment(p, SEG)
            t_sf.append(time.perf_counter() - t)
        except Exception as exc:  # noqa: BLE001
            errs["sfseek"] += 1
            print("   sfseek error:", repr(exc)[:150])

    def line(tag: str, xs: list[float]) -> str:
        return (
            f"{tag}: mean={st.mean(xs) * 1e3:7.1f} ms  median={st.median(xs) * 1e3:7.1f}  p90={pct(xs, 0.9) * 1e3:7.1f}  n={len(xs)}"
            if xs
            else f"{tag}: no data"
        )

    print(
        "   duration s: mean=%.1f median=%.1f p90=%.1f max=%.1f | share <=10 s: %.2f"
        % (st.mean(durs), st.median(durs), pct(durs, 0.9), max(durs), sum(d <= 10 for d in durs) / len(durs))
    )
    print("   " + line("A full  ", t_full))
    print("   " + line("B ffmpeg", t_ff))
    print("   " + line("C sfseek", t_sf))
    print("   errors:", errs)
    summary.append(
        (
            name,
            st.mean(t_full),
            st.mean(t_ff) if t_ff else float("nan"),
            st.mean(t_sf) if t_sf else float("nan"),
            st.mean(durs),
        )
    )
    sys.stdout.flush()

print("\nSUMMARY (mean ms per clip; clips/s for one worker)")
for name, a, b, c, d in summary:
    print(
        f"   {name:22s} dur={d:6.1f}s  full={a * 1e3:7.1f} ({1 / a:5.1f}/s)  ffmpeg={b * 1e3:7.1f} ({1 / b:5.1f}/s)  sfseek={c * 1e3:7.1f} ({1 / c:5.1f}/s)"
    )
