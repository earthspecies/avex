"""Crop-on-read for training: load only the window that will be used, not the whole recording.

alp-data datasets call ``read_audio(path)`` and return the full recording; the collater then
keeps a 5-10 s crop. For long recordings (xeno-canto, iNaturalist) nearly all of the bytes read
and decoded are thrown away, and the data loader becomes the training bottleneck.

``install()`` wraps the ``read_audio`` used by the dataset modules. While a *plan* is active in
the current thread (set by ``avex.data.dataset.AudioDataset`` around one item fetch), the
wrapper reads just one window of ``seg_seconds``:

* placed uniformly at random, or
* placed (uniformly) so that it contains ``centre`` seconds, when the plan carries a
  pseudolabel event to aim at.

The chosen start time is reported back so event times can be shifted. Without an active plan,
or if the segment read fails, the original full-file read is used.

Two read methods:
* ``sfseek`` - soundfile over an fsspec handle with a small block cache: header, seek, read.
* ``ffmpeg`` - alp-data's time-range ``read_audio`` (ffmpeg HTTP range requests on GCS); needs
  alp-data >= 1.11 / branch ``david-nlm-alp``.
"""

from __future__ import annotations

import logging
import random
import sys
import threading
from typing import Any, Callable

import numpy as np

logger = logging.getLogger(__name__)

_state = threading.local()
_original_read_audio: Callable[..., Any] | None = None
_warned: set[str] = set()


def set_plan(seg_seconds: float, centre: float | None = None, method: str = "sfseek") -> None:
    """Activate a segment plan for the next read in this thread."""
    _state.plan = (float(seg_seconds), centre, method)
    _state.start = 0.0


def pop_start() -> float:
    """Clear the plan and return the start time (seconds) of the segment that was read.

    Returns
    -------
    float
        Segment start in seconds (0.0 if the whole file was read).
    """
    start = getattr(_state, "start", 0.0)
    _state.plan = None
    _state.start = 0.0
    return float(start)


def _choose_start(n_frames: int, want: int, sr: int, centre: float | None) -> int:
    if n_frames <= want:
        return 0
    last = n_frames - want
    if centre is None:
        return random.randint(0, last)
    c = int(centre * sr)
    lo = max(0, min(c - want + 1, last))
    hi = max(lo, min(c, last))
    return random.randint(lo, hi)


def _read_sfseek(path: Any, seg_seconds: float, centre: float | None) -> tuple[np.ndarray, int, float]:  # noqa: ANN401
    import soundfile as sf
    from alp_data.io import anypath, filesystem_from_path

    path = anypath(path)
    fs = filesystem_from_path(path)
    try:
        handle = fs.open(str(path), "rb", block_size=2**18, cache_type="readahead")
    except TypeError:  # local filesystems do not take block cache arguments
        handle = fs.open(str(path), "rb")
    with handle as f, sf.SoundFile(f) as snd:
        sr, n_frames = snd.samplerate, snd.frames
        want = int(seg_seconds * sr)
        start = _choose_start(n_frames, want, sr, centre)
        if start:
            snd.seek(start)
        audio = snd.read(min(want, n_frames), dtype="float32", always_2d=False)
    return audio, sr, start / sr


def _read_ffmpeg(path: Any, seg_seconds: float, centre: float | None) -> tuple[np.ndarray, int, float]:  # noqa: ANN401
    from alp_data.io.read_utils import get_audio_info

    info = get_audio_info(path)
    sr, n_frames = int(info["sr"]), int(info["num_frames"])
    want = int(seg_seconds * sr)
    start = _choose_start(n_frames, want, sr, centre)
    t0 = start / sr
    audio, sr2 = _original_read_audio(path, start_time=t0, end_time=min(n_frames / sr, t0 + seg_seconds))
    return audio, sr2, t0


# --------------------------------------------------------------------------- #
#  Lean GCS reader: one pooled HTTPS GET per file + in-memory decode
# --------------------------------------------------------------------------- #
_lean_enabled = False
_creds = None
_creds_lock = threading.Lock()


def enable_lean_gcs(enabled: bool = True) -> None:
    """Route plain ``read_audio(gs://...)`` calls through the lean reader in this process."""
    global _lean_enabled  # noqa: PLW0603
    _lean_enabled = enabled


def _token() -> str:
    global _creds  # noqa: PLW0603
    import google.auth
    import google.auth.transport.requests

    with _creds_lock:
        if _creds is None:
            _creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/devstorage.read_only"])
        if not _creds.valid:
            _creds.refresh(google.auth.transport.requests.Request())
        return _creds.token


def lean_read_gcs(path: Any) -> tuple[np.ndarray, int]:  # noqa: ANN401
    """Read a whole ``gs://`` audio file with a keep-alive HTTPS session (one per thread).

    alp-data's gcsfs path costs ~100 ms per file regardless of size (request overhead, not
    bytes); a pooled GET avoids most of it and releases the GIL while waiting, so a thread
    pool inside each DataLoader worker scales.

    Returns
    -------
    tuple[np.ndarray, int]
        Audio as float32 (frames,) or (frames, channels), and the sample rate.
    """
    import io
    import urllib.parse

    import requests
    import soundfile as sf

    local = local_mirror_path(path)
    if local is not None:
        return sf.read(local, dtype="float32", always_2d=False)

    sess = getattr(_state, "session", None)
    if sess is None:
        sess = _state.session = requests.Session()
    bucket, _, blob = str(path)[len("gs://") :].partition("/")
    url = f"https://storage.googleapis.com/{bucket}/{urllib.parse.quote(blob, safe='/')}"
    resp = sess.get(url, headers={"Authorization": f"Bearer {_token()}"}, timeout=120)
    resp.raise_for_status()
    return sf.read(io.BytesIO(resp.content), dtype="float32", always_2d=False)


_HEADER_BYTES = 8192


def _parse_wav_header(head: bytes) -> tuple[int, int, int, int, int]:
    """Parse a RIFF/WAVE header.

    Returns
    -------
    tuple[int, int, int, int, int]
        (sample_rate, channels, bytes_per_sample, data_offset, data_size_in_header).

    Raises
    ------
    ValueError
        If this is not 16-bit PCM WAV or the data chunk is not within ``head``.
    """
    import struct

    if head[:4] != b"RIFF" or head[8:12] != b"WAVE":
        raise ValueError("not a RIFF/WAVE file")
    pos, fmt = 12, None
    while pos + 8 <= len(head):
        chunk, size = head[pos : pos + 4], struct.unpack("<I", head[pos + 4 : pos + 8])[0]
        if chunk == b"fmt ":
            fmt = struct.unpack("<HHIIHH", head[pos + 8 : pos + 24])
        elif chunk == b"data":
            if fmt is None:
                raise ValueError("data chunk before fmt chunk")
            tag, channels, sr, _, _, bits = fmt
            if tag != 1 or bits != 16:
                raise ValueError(f"unsupported WAV encoding (format tag {tag}, {bits} bit)")
            return sr, channels, 2, pos + 8, size
        pos += 8 + size + (size & 1)
    raise ValueError("data chunk not found in header bytes")


# --------------------------------------------------------------------------- #
#  Local mirror: a copy of (part of) the bucket on shared or node-local disk
# --------------------------------------------------------------------------- #
# AVEX_AUDIO_MIRROR=<dir>: a file gs://<bucket>/<blob> is read from <dir>/<bucket>/<blob> when
# that file exists (see scripts/perch2/stage_audio_mirror.py), else from GCS as usual.
# Measured on an H100 node, one process, 8 threads, random 10 s windows: GCS 129 windows/s at
# 6.1 ms CPU each; NFS 896/s cold and 3,600/s once cached, at 1.5 ms / 0.8 ms CPU each.
def local_mirror_path(path: Any) -> str | None:  # noqa: ANN401
    """Return the mirrored local file for a ``gs://`` path, or None if there is no mirror copy.

    Returns
    -------
    str | None
        Local path of the mirrored file, or None.
    """
    import os

    root = os.environ.get("AVEX_AUDIO_MIRROR")
    p = str(path)
    if not root or not p.startswith("gs://"):
        return None
    local = os.path.join(root, p[len("gs://") :])
    return local if os.path.exists(local) else None


def _read_local_window(fp: str, seg_seconds: float, centre: float | None) -> tuple[np.ndarray, int, float]:
    """Read one window of a local 16-bit PCM WAV (header, seek, read).

    Returns
    -------
    tuple[np.ndarray, int, float]
        Audio (float32), sample rate and window start in seconds.
    """
    import os

    with open(fp, "rb") as fh:
        sr, channels, width, data_off, _ = _parse_wav_header(fh.read(_HEADER_BYTES))
        block = channels * width
        n_frames = (os.fstat(fh.fileno()).st_size - data_off) // block
        want = int(seg_seconds * sr)
        start = _choose_start(n_frames, want, sr, centre)
        fh.seek(data_off + start * block)
        raw = fh.read(min(want, n_frames) * block)
    audio = np.frombuffer(raw[: len(raw) - len(raw) % block], dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        audio = audio.reshape(-1, channels)
    return audio, sr, start / sr


def _read_lean_range(path: Any, seg_seconds: float, centre: float | None) -> tuple[np.ndarray, int, float]:  # noqa: ANN401
    """Read one window of a 16-bit PCM WAV on GCS with two small pooled range requests.

    The first request fetches the header (and the object size); the second fetches exactly
    the window's samples. A 10 s window of 32 kHz mono audio is 0.64 MB, against ~2.5 MB for
    an average xeno-canto recording, and the node's network throughput is what caps training.

    Returns
    -------
    tuple[np.ndarray, int, float]
        Audio (float32), sample rate and window start in seconds.
    """
    import urllib.parse

    import requests

    local = local_mirror_path(path)
    if local is not None:
        return _read_local_window(local, seg_seconds, centre)

    sess = getattr(_state, "session", None)
    if sess is None:
        sess = _state.session = requests.Session()
    bucket, _, blob = str(path)[len("gs://") :].partition("/")
    url = f"https://storage.googleapis.com/{bucket}/{urllib.parse.quote(blob, safe='/')}"
    auth = {"Authorization": f"Bearer {_token()}"}

    r = sess.get(url, headers={**auth, "Range": f"bytes=0-{_HEADER_BYTES - 1}"}, timeout=120)
    r.raise_for_status()
    head = r.content
    total = int(r.headers["Content-Range"].rsplit("/", 1)[1]) if r.status_code == 206 else len(head)
    sr, channels, width, data_off, _ = _parse_wav_header(head)
    block = channels * width
    n_frames = (total - data_off) // block
    want = int(seg_seconds * sr)
    start = _choose_start(n_frames, want, sr, centre)
    n_read = min(want, n_frames)
    lo, hi = data_off + start * block, data_off + (start + n_read) * block
    if hi <= len(head):
        raw = head[lo:hi]
    else:
        r2 = sess.get(url, headers={**auth, "Range": f"bytes={lo}-{hi - 1}"}, timeout=120)
        r2.raise_for_status()
        raw = r2.content
    audio = np.frombuffer(raw[: len(raw) - len(raw) % block], dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        audio = audio.reshape(-1, channels)
    return audio, sr, start / sr


def _full_read(path: Any) -> tuple[np.ndarray, int]:  # noqa: ANN401
    if _lean_enabled and str(path).startswith("gs://"):
        try:
            return lean_read_gcs(path)
        except Exception as exc:  # noqa: BLE001 - fall back to alp-data's reader, warn once per type
            key = "lean:" + type(exc).__name__
            if key not in _warned:
                _warned.add(key)
                logger.warning("Lean GCS read failed (%s: %s); using alp-data read_audio for such files", key, exc)
    return _original_read_audio(path)


def _planned_read_audio(path: Any, *args: Any, **kwargs: Any) -> tuple[np.ndarray, int]:  # noqa: ANN401
    plan = getattr(_state, "plan", None)
    if args or kwargs:
        return _original_read_audio(path, *args, **kwargs)
    if plan is None:
        return _full_read(path)
    seg_seconds, centre, method = plan
    try:
        if method == "lean_range" and str(path).startswith("gs://"):
            try:
                audio, sr, start = _read_lean_range(path, seg_seconds, centre)
            except ValueError:  # not 16-bit PCM WAV: use the general seek reader for this file
                audio, sr, start = _read_sfseek(path, seg_seconds, centre)
        else:
            reader = _read_ffmpeg if method == "ffmpeg" else _read_sfseek
            audio, sr, start = reader(path, seg_seconds, centre)
        _state.start = start
        return audio, sr
    except Exception as exc:  # noqa: BLE001 - fall back to the full read, warn once per error type
        key = type(exc).__name__
        if key not in _warned:
            _warned.add(key)
            logger.warning("Segment read failed (%s: %s); falling back to full-file reads for such files", key, exc)
        _state.start = 0.0
        return _full_read(path)


def install() -> int:
    """Wrap ``read_audio`` in every loaded dataset module (idempotent).

    Returns
    -------
    int
        Number of modules patched by this call.
    """
    global _original_read_audio  # noqa: PLW0603
    import alp_data.io as alp_io

    if _original_read_audio is None:
        _original_read_audio = alp_io.read_audio
    patched = 0
    for name, module in list(sys.modules.items()):
        if module is None or not (name.startswith("alp_data.datasets.") or name.startswith("avex.data.")):
            continue
        if getattr(module, "read_audio", None) is _original_read_audio:
            module.read_audio = _planned_read_audio
            patched += 1
    return patched
