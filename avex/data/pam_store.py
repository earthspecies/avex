"""GCS-backed soundscape window store for the train collater (pseudolabelled PAM soundscapes).

Same role as the NFS soundscape store of ``Collater._inject_soundscapes`` (``ss_store`` / ``ss_prob`` / ``ss_mode`` /
``ss_floor`` / ``ss_hard`` / ``ss_min_conf`` / ``ss_pool_frac`` / ``ss_snr_db``), but the audio is NOT in the store:
the store directory (small, on NFS; written by ``scripts/perch2/pam_pipeline.py build``) holds

  meta.json     {"format": "pam_gcs_windows_v1", "species": [...], "window_s": 10, "half_s": 5, "sr": 32000, ...}
  files.json    list of audio files (gs:// 32 kHz mono FLAC or WAV)
  windows.npz   file_idx (int32), t0 (float32 s) per 10 s window; CSR over the 2 halves of every window
                (row 2*j + h): indptr, cls (store class), prob (float16)

and each injected 5 s / 10 s window is read from its file: from a node-local copy when one exists
(``PAM_CACHE_DIR``/<bucket>/<blob>, e.g. staged by the train job; also ``AVEX_AUDIO_MIRROR``), else from GCS: small
files with one GET, long files through a seekable range-request file object (FLAC seek). Reads of one batch run in a
thread pool. A window that cannot be read leaves its item unchanged (warned once per error type).

Selected by ``avex.data.dataset.Collater._inject_soundscapes`` when the ``ss_store`` meta.json has this format; the
NFS stores keep their original code path.
"""

from __future__ import annotations

import io
import json
import logging
import os
import random
import threading
from typing import Any

import numpy as np
import torch

logger = logging.getLogger(__name__)

FORMAT = "pam_gcs_windows_v1"
_SMALL_FILE = 16 * 2**20  # read whole files below this size
_BLOCK = 2**18
_remote_cache: dict[str, bool] = {}
_stores: dict[str, "WindowStore"] = {}
_pool: dict[int, Any] = {}
_warned: set[str] = set()
_lock = threading.Lock()
_local = threading.local()


def _paths(ss_store: Any) -> list[str]:  # noqa: ANN401
    return [str(x) for x in ss_store] if isinstance(ss_store, (list, tuple)) else [str(ss_store)]


def is_remote_store(ss_store: Any) -> bool:  # noqa: ANN401
    """True if every store in ``ss_store`` is a GCS window store (meta.json format ``pam_gcs_windows_v1``)."""
    out = True
    for p in _paths(ss_store):
        if p not in _remote_cache:
            try:
                with open(os.path.join(os.path.expanduser(p), "meta.json")) as fh:
                    _remote_cache[p] = json.load(fh).get("format") == FORMAT
            except Exception:  # noqa: BLE001
                _remote_cache[p] = False
        out = out and _remote_cache[p]
    return out


# --------------------------------------------------------------------------- audio access
def _session():  # noqa: ANN202
    import requests

    s = getattr(_local, "session", None)
    if s is None:
        s = _local.session = requests.Session()
    return s


def _url(path: str) -> str:
    import urllib.parse

    bucket, _, blob = path[len("gs://") :].partition("/")
    return f"https://storage.googleapis.com/{bucket}/{urllib.parse.quote(blob, safe='/')}"


def _auth() -> dict[str, str]:
    from avex.data import segment_reader

    return {"Authorization": f"Bearer {segment_reader._token()}"}


class _RangeFile(io.RawIOBase):
    """Read-only seekable file over HTTP range requests with a small block cache (for soundfile seeks)."""

    def __init__(self, path: str, size: int) -> None:
        self.url, self.size, self.pos = _url(path), size, 0
        self.blocks: dict[int, bytes] = {}

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, off: int, whence: int = 0) -> int:
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def _block(self, b: int) -> bytes:
        if b not in self.blocks:
            lo, hi = b * _BLOCK, min(self.size, (b + 1) * _BLOCK) - 1
            r = _session().get(self.url, headers={**_auth(), "Range": f"bytes={lo}-{hi}"}, timeout=120)
            r.raise_for_status()
            if len(self.blocks) > 64:
                self.blocks.clear()
            self.blocks[b] = r.content
        return self.blocks[b]

    def read(self, n: int = -1) -> bytes:
        if self.pos >= self.size:
            return b""
        end = self.size if n is None or n < 0 else min(self.size, self.pos + n)
        out = bytearray()
        while self.pos < end:
            b = self.pos // _BLOCK
            blk = self._block(b)
            take = blk[self.pos - b * _BLOCK : end - b * _BLOCK]
            out += take
            self.pos += len(take)
        return bytes(out)

    def readinto(self, buf: Any) -> int:  # noqa: ANN401
        data = self.read(len(buf))
        buf[: len(data)] = data
        return len(data)


def _local_copy(path: str) -> str | None:
    for env in ("PAM_CACHE_DIR", "AVEX_AUDIO_MIRROR"):
        root = os.environ.get(env)
        if root and path.startswith("gs://"):
            fp = os.path.join(root, path[len("gs://") :])
            if os.path.exists(fp):
                return fp
    return None


def read_window(path: str, start_s: float, seconds: float, sr: int) -> np.ndarray:
    """``seconds`` of mono float32 audio from ``start_s`` (zero-padded at the end of the file)."""
    import soundfile as sf

    want = int(round(seconds * sr))
    local = _local_copy(path)
    if local is not None:
        handle: Any = local
    else:
        sizes = _local.__dict__.setdefault("sizes", {})
        size = sizes.get(path)
        if size is None:
            r = _session().get(_url(path), headers={**_auth(), "Range": "bytes=0-0"}, timeout=60)
            r.raise_for_status()
            size = sizes[path] = int(r.headers["Content-Range"].rsplit("/", 1)[1])
        if size <= _SMALL_FILE:
            r = _session().get(_url(path), headers=_auth(), timeout=120)
            r.raise_for_status()
            handle = io.BytesIO(r.content)
        else:
            handle = _RangeFile(path, size)
    with sf.SoundFile(handle) as f:
        if f.samplerate != sr:
            raise ValueError(f"{path}: sample rate {f.samplerate} != {sr}")
        f.seek(min(int(round(start_s * sr)), max(0, f.frames - 1)))
        a = f.read(want, dtype="float32", always_2d=True).mean(axis=1)
    if a.size < want:
        a = np.pad(a, (0, want - a.size))
    return a.astype(np.float32)


# --------------------------------------------------------------------------- store
class WindowStore:
    def __init__(self, root: str, species_index: dict[str, int] | None, min_conf: float, pool_frac: float) -> None:
        root = os.path.expanduser(root)
        with open(os.path.join(root, "meta.json")) as fh:
            self.meta = json.load(fh)
        with open(os.path.join(root, "files.json")) as fh:
            self.files = json.load(fh)
        names = self.meta["species"]
        index = species_index or {n: i for i, n in enumerate(names)}
        self.cols = np.array([index.get(n, -1) for n in names], dtype=np.int64)
        z = np.load(os.path.join(root, "windows.npz"))
        self.file, self.t0 = z["file_idx"], z["t0"]
        self.indptr, self.cls, self.prob = z["indptr"], z["cls"], z["prob"].astype(np.float32)
        self.half_s = float(self.meta.get("half_s", 5.0))
        n = len(self.file)
        # highest probability per window over the classes this run has (ss_min_conf)
        usable = self.cols[self.cls] >= 0 if len(self.cls) else np.zeros(0, bool)
        p = np.where(usable, self.prob, 0.0)
        row_max = np.zeros(2 * n, np.float32)
        nz = np.flatnonzero(np.diff(self.indptr) > 0)
        if len(nz):
            row_max[nz] = np.maximum.reduceat(p, self.indptr[nz])
        win_max = row_max.reshape(n, 2).max(axis=1) if n else row_max
        keep = np.flatnonzero(win_max >= min_conf)
        if pool_frac < 1.0:
            keep = keep[keep < int(round(pool_frac * n))]
        self.keep = keep
        logger.info(
            "PAM window store %s: %d files, %d windows (%d usable), %d classes (%d in this run)",
            root, len(self.files), n, len(keep), len(names), int((self.cols >= 0).sum()),
        )

    def probs(self, j: int, half: int | None) -> np.ndarray:
        out = np.zeros(len(self.cols), np.float32)
        for h in ((0, 1) if half is None else (half,)):
            a, b = self.indptr[2 * j + h], self.indptr[2 * j + h + 1]
            np.maximum.at(out, self.cls[a:b], self.prob[a:b])
        return out

    def read(self, j: int, half: int | None, sr: int) -> np.ndarray:
        start = float(self.t0[j]) + (self.half_s * half if half is not None else 0.0)
        seconds = self.half_s if half is not None else 2 * self.half_s
        return read_window(self.files[int(self.file[j])], start, seconds, sr)


def _store(path: str, col: Any) -> WindowStore:  # noqa: ANN401
    with _lock:
        st = _stores.get(path)
        if st is None:
            st = _stores[path] = WindowStore(
                path,
                getattr(col, "ss_species_map", None) or None,
                float(getattr(col, "ss_min_conf", 0.0)),
                float(getattr(col, "ss_pool_frac", 1.0)),
            )
    return st


def _threads() -> Any:  # noqa: ANN401
    pid = os.getpid()
    if pid not in _pool:
        from concurrent.futures import ThreadPoolExecutor

        _pool[pid] = ThreadPoolExecutor(int(os.environ.get("PAM_READ_THREADS", "16")))
    return _pool[pid]


def inject(
    col: Any,  # noqa: ANN401  (the Collater)
    audios: list[torch.Tensor],
    batch: list[dict[str, Any]],
    species_sets: list[list[int]],
    target_seconds: int,
) -> tuple[list[torch.Tensor], tuple[torch.Tensor, torch.Tensor] | None]:
    """``Collater._inject_soundscapes`` for GCS window stores (same modes, targets and return value)."""
    sr = int(col.sr)
    half = 5 * sr
    total = audios[0].size(-1)
    if total not in (half, 2 * half):
        return audios, None
    stores = [_store(p, col) for p in _paths(col.ss_store)]
    n_cls = int((col.multihead_sizes or {}).get("species", 0))
    soft = torch.zeros((len(audios), max(n_cls, 1)), dtype=torch.float32)
    only = torch.zeros(len(audios), dtype=torch.bool)
    mode = getattr(col, "ss_mode", "replace")
    floor = float(getattr(col, "ss_floor", 0.1))
    hard = getattr(col, "ss_hard", None)
    lo, hi = getattr(col, "ss_snr_db", (0.0, 15.0))
    picks = []
    for i in range(len(audios)):
        if random.random() >= col.ss_prob:
            continue
        st = stores[random.randrange(len(stores))]
        if len(st.keep) == 0:
            continue
        j = int(st.keep[random.randrange(len(st.keep))])
        picks.append((i, st, j, random.randrange(2) if total == half else None))
    if not picks:
        return audios, (soft, only)

    def fetch(pk: tuple) -> np.ndarray | None:
        _, st, j, h = pk
        try:
            return st.read(j, h, sr)
        except Exception as exc:  # noqa: BLE001
            key = type(exc).__name__
            if key not in _warned:
                _warned.add(key)
                logger.warning("PAM window read failed (%s: %s); such items are left unchanged", key, exc)
            return None

    clips = list(_threads().map(fetch, picks))
    out = list(audios)
    for (i, st, j, h), clip in zip(picks, clips, strict=True):
        if clip is None:
            continue
        clip_t = torch.from_numpy(clip[:total])
        p = st.probs(j, h)
        p = np.where(p >= float(hard), 1.0, 0.0) if hard is not None else np.where(p >= floor, p, 0.0)
        ok = st.cols >= 0
        soft[i, torch.from_numpy(st.cols[ok])] = torch.from_numpy(p[ok].astype(np.float32))
        wav = audios[i]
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
            if i < len(species_sets):
                species_sets[i].clear()
            item = batch[i]
            item["mh_species"], item["mh_lifestage"], item["mh_source"] = -1, -1, -1
            item.pop("mh_nocall", None)
            for k in ("mh_calltype", "mh_audioset", "mh_bg_listed"):
                if k in item:
                    item[k] = []
    return out, (soft, only)
