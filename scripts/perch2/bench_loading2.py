# ruff: noqa: B007, B023
"""Find the fastest way to feed training: reader variants, thread scaling, and the GPU ceiling.

1. Readers on N random xeno-canto + iNaturalist 32 kHz files (wall and CPU time per clip):
     alp      : alp_data read_audio (gcsfs)                      - what training uses today
     lean     : one pooled HTTPS GET (requests keep-alive) + soundfile decode from memory
   each sequentially and with a thread pool, to see how far I/O parallelism scales in ONE
   process (i.e. per DataLoader worker).
2. GPU ceiling: full multi-head training steps on synthetic audio (no data loading).
3. Node-local disk space (for a possible local copy of the audio).
"""

from __future__ import annotations

import importlib
import io
import os
import random
import shutil
import sys
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import soundfile as sf

N = int(sys.argv[1]) if len(sys.argv) > 1 else 240
random.seed(0)

for d in ("/scratch", "/tmp", "/dev/shm", os.path.expanduser("~")):
    try:
        u = shutil.disk_usage(d)
        print(f"disk {d}: total={u.total / 1e12:.2f} TB free={u.free / 1e12:.2f} TB")
    except Exception as exc:  # noqa: BLE001
        print("disk", d, repr(exc))
print("cpus available:", len(os.sched_getaffinity(0)))

# ------------------------------------------------------------------ paths
from alp_data.dataset import DatasetConfig, dataset_from_config  # noqa: E402
from alp_data.io import anypath, read_audio  # noqa: E402

paths = []
for spec in (
    {"dataset_name": "xeno-canto", "split": "train", "version": "0.2.0", "sample_rate": 32000},
    {"dataset_name": "inaturalist", "split": "train", "version": "0.2.0", "sample_rate": 32000},
):
    ds, _ = dataset_from_config(DatasetConfig(**spec))
    print(spec["dataset_name"], type(ds).__name__, "rows", len(ds))
    mod = importlib.import_module(type(ds).__module__)
    captured: list = []
    orig = mod.read_audio
    mod.read_audio = lambda p, *a, **k: (captured.append(p), (np.zeros(8, dtype=np.float32), 32000))[1]
    for i in random.sample(range(len(ds)), N // 2):
        try:
            ds[i]
        except Exception as exc:  # noqa: BLE001
            print("row error", repr(exc)[:100])
    mod.read_audio = orig
    paths += [str(anypath(p)) for p in captured]
random.shuffle(paths)
print("files:", len(paths), "e.g.", paths[0])

# ------------------------------------------------------------------ lean reader
import google.auth  # noqa: E402
import google.auth.transport.requests  # noqa: E402
import requests  # noqa: E402

_creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/devstorage.read_only"])
_creds_lock = threading.Lock()
_tls = threading.local()


def _token() -> str:
    if not _creds.valid:
        with _creds_lock:
            if not _creds.valid:
                _creds.refresh(google.auth.transport.requests.Request())
    return _creds.token


def lean_read(path: str) -> tuple[np.ndarray, int]:
    sess = getattr(_tls, "sess", None)
    if sess is None:
        sess = _tls.sess = requests.Session()
    bucket, _, blob = path[len("gs://") :].partition("/")
    url = f"https://storage.googleapis.com/{bucket}/{urllib.parse.quote(blob, safe='/')}"
    r = sess.get(url, headers={"Authorization": f"Bearer {_token()}"}, timeout=60)
    r.raise_for_status()
    return sf.read(io.BytesIO(r.content), dtype="float32", always_2d=False)


def alp_read(path: str) -> tuple[np.ndarray, int]:
    a, sr = read_audio(anypath(path))
    return a.astype(np.float32), sr


def run(tag: str, fn, files: list[str], threads: int) -> None:  # noqa: ANN001
    t0, c0 = time.perf_counter(), time.process_time()
    secs = 0.0
    errors = 0

    def one(p: str) -> float:
        try:
            a, sr = fn(p)
            return len(a) / sr
        except Exception as exc:  # noqa: BLE001
            print("  error", tag, repr(exc)[:120])
            return -1.0

    if threads <= 1:
        res = [one(p) for p in files]
    else:
        with ThreadPoolExecutor(threads) as ex:
            res = list(ex.map(one, files))
    errors = sum(r < 0 for r in res)
    secs = sum(r for r in res if r > 0)
    wall, cpu = time.perf_counter() - t0, time.process_time() - c0
    n = len(files)
    print(
        f"{tag:6s} threads={threads:3d}: {n / wall:7.1f} clips/s per process | wall {wall / n * 1e3:6.1f} ms/clip"
        f" | cpu {cpu / n * 1e3:6.1f} ms/clip | audio {secs / max(1, n - errors):5.1f} s/clip | errors {errors}",
        flush=True,
    )


print("\n== readers (first call of each includes connection setup)")
warm = paths[:8]
run("alp", alp_read, warm, 1)
run("lean", lean_read, warm, 1)
k = len(paths) // 6
run("alp", alp_read, paths[0:k], 1)
run("lean", lean_read, paths[k : 2 * k], 1)
run("alp", alp_read, paths[2 * k : 3 * k], 8)
run("lean", lean_read, paths[3 * k : 4 * k], 8)
run("lean", lean_read, paths[4 * k : 5 * k], 16)
run("lean", lean_read, paths[5 * k : 6 * k], 32)

# ------------------------------------------------------------------ GPU ceiling
import torch  # noqa: E402

if torch.cuda.is_available():
    from avex.configs import AudioConfig
    from avex.models.efficientnet_multihead import Model
    from avex.training.multihead_strategy import MultiHeadSettings, MultiHeadStrategy

    print("\n== GPU ceiling (synthetic audio, full multi-head step incl. optimizer)")
    ac = AudioConfig(
        sample_rate=32000,
        n_fft=1024,
        hop_length=320,
        win_length=640,
        n_mels=128,
        representation="perch_log_mel",
        normalize=False,
        center=False,
        target_length_seconds=5,
        extra_config={"f_min": 60.0, "f_max": 16000.0},
    )
    sizes = {"species": 15000, "audioset": 527, "calltype": 14, "lifestage": 3}
    for n_sources in (1_500_000, 0):
        model = Model(
            pretrained=False,
            device="cuda",
            audio_config=ac,
            efficientnet_variant="b3",
            head_sizes=sizes,
            num_sources=n_sources,
            dropout=0.49,
        )
        model.train()
        opt = torch.optim.Adam(model.parameters(), lr=1e-4)
        strategy = MultiHeadStrategy(None, torch.device("cuda"), MultiHeadSettings())
        for secs, bs in ((5, 256), (10, 128)):
            g = torch.Generator().manual_seed(0)
            batch = {
                "raw_wav": torch.randn(bs, secs * 32000, generator=g).cuda() * 0.1,
                "mh_species": torch.randint(0, sizes["species"], (bs,), generator=g).cuda(),
                "mh_lifestage": torch.randint(-1, 3, (bs,), generator=g).cuda(),
                "mh_source": torch.randint(0, max(1, n_sources), (bs,), generator=g).cuda(),
                "mh_audioset": torch.zeros(bs, 527).cuda(),
                "mh_calltype": torch.zeros(bs, 14).cuda(),
            }
            times = []
            for it in range(14):
                torch.cuda.synchronize()
                t = time.perf_counter()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    res = strategy.forward(model, batch)
                opt.zero_grad()
                res.loss.backward()
                opt.step()
                torch.cuda.synchronize()
                times.append(time.perf_counter() - t)
            step = float(np.median(times[4:]))
            print(
                f"sources={n_sources:>9d} {secs:2d}s x bs{bs}: {step * 1e3:6.1f} ms/step = {1 / step:5.2f} steps/s"
                f" = {bs / step:6.0f} clips/s | peak mem {torch.cuda.max_memory_allocated() / 2**30:5.1f} GiB",
                flush=True,
            )
        del model, opt
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
