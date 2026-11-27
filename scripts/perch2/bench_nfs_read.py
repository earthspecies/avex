# ruff: noqa: B023, E501, F821
"""Would a copy of the fast-mode training audio on NFS (or node-local disk) speed up loading?

Takes N random xeno-canto / iNaturalist 32 kHz training files and times reading one random 10 s
window from each, with 1 / 8 / 32 threads in one process (one DataLoader worker), from:
  gcs     - the current path: two pooled HTTPS range requests per window
  nfs     - the same files copied to the shared home (page cache evicted first, so reads hit NFS)
  nfs-hot - the same again without eviction (what repeated epochs would see while cached)
  scratch - node-local disk copy (page cache evicted)
Also reports the copy throughput, i.e. how long staging the whole set would take.
"""

from __future__ import annotations

import importlib
import os
import random
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from avex.data import segment_reader as sr

N = int(sys.argv[1]) if len(sys.argv) > 1 else 300
SEG = 10.0
random.seed(0)
NFS_DIR = os.path.expanduser("~/esp-data-dev/perch2/bench_nfs")
SCRATCH_DIR = f"/scratch/{os.environ['USER']}/bench_nfs_{os.environ.get('SLURM_JOB_ID', 'x')}"

from alp_data.dataset import DatasetConfig, dataset_from_config  # noqa: E402
from alp_data.io import anypath  # noqa: E402

paths = []
for spec in (
    {"dataset_name": "xeno-canto", "split": "train", "version": "0.2.0", "sample_rate": 32000},
    {"dataset_name": "inaturalist", "split": "train", "version": "0.2.0", "sample_rate": 32000},
):
    ds, _ = dataset_from_config(DatasetConfig(**spec))
    mod = importlib.import_module(type(ds).__module__)
    captured: list = []
    orig = mod.read_audio
    mod.read_audio = lambda p, *a, **k: (captured.append(p), (np.zeros(8, dtype=np.float32), 32000))[1]
    for i in random.sample(range(len(ds)), N // 2):
        try:
            ds[i]
        except Exception:  # noqa: BLE001
            pass
    mod.read_audio = orig
    paths += [str(anypath(p)) for p in captured]
print("files:", len(paths))

# ---- copy to NFS and scratch, timing the GCS download and the writes
os.makedirs(NFS_DIR, exist_ok=True)
os.makedirs(SCRATCH_DIR, exist_ok=True)


def fetch(p: str) -> bytes:
    import urllib.parse

    import requests

    bucket, _, blob = p[len("gs://") :].partition("/")
    url = f"https://storage.googleapis.com/{bucket}/{urllib.parse.quote(blob, safe='/')}"
    r = requests.get(url, headers={"Authorization": f"Bearer {sr._token()}"}, timeout=300)
    r.raise_for_status()
    return r.content


t0 = time.perf_counter()
with ThreadPoolExecutor(32) as ex:
    blobs = list(ex.map(fetch, paths))
t_dl = time.perf_counter() - t0
total = sum(len(b) for b in blobs)
print(
    f"download: {total / 1e6:.0f} MB in {t_dl:.1f}s = {total / 1e6 / t_dl:.0f} MB/s with 32 threads; mean file {total / len(blobs) / 1e6:.2f} MB"
)


def write_all(folder: str) -> tuple[list[str], float]:
    t = time.perf_counter()
    out = []
    for i, b in enumerate(blobs):
        fp = os.path.join(folder, f"{i:05d}.wav")
        with open(fp, "wb") as fh:
            fh.write(b)
            fh.flush()
            os.fsync(fh.fileno())
        out.append(fp)
    return out, time.perf_counter() - t


nfs_files, t_nfs = write_all(NFS_DIR)
scr_files, t_scr = write_all(SCRATCH_DIR)
print(f"write+fsync: NFS {total / 1e6 / t_nfs:.0f} MB/s, scratch {total / 1e6 / t_scr:.0f} MB/s (single thread)")
del blobs


def evict(files: list[str]) -> None:
    for fp in files:
        fd = os.open(fp, os.O_RDONLY)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        os.close(fd)


def read_local(fp: str) -> int:
    with open(fp, "rb") as fh:
        head = fh.read(8192)
        rate, ch, width, off, _ = sr._parse_wav_header(head)
        size = os.fstat(fh.fileno()).st_size
        block = ch * width
        n_frames = (size - off) // block
        want = int(SEG * rate)
        start = random.randint(0, max(0, n_frames - want))
        fh.seek(off + start * block)
        raw = fh.read(min(want, n_frames) * block)
    return len(np.frombuffer(raw[: len(raw) - len(raw) % block], dtype="<i2"))


def read_gcs(p: str) -> int:
    a, _, _ = sr._read_lean_range(p, SEG, None)
    return len(a)


def run(tag: str, fn, items: list[str], threads: int) -> None:  # noqa: ANN001
    t, c = time.perf_counter(), time.process_time()
    if threads <= 1:
        n = [fn(x) for x in items]
    else:
        with ThreadPoolExecutor(threads) as ex:
            n = list(ex.map(fn, items))
    wall, cpu = time.perf_counter() - t, time.process_time() - c
    print(
        f"{tag:8s} threads={threads:2d}: {len(items) / wall:8.1f} windows/s | wall {wall / len(items) * 1e3:6.2f} ms | cpu {cpu / len(items) * 1e3:5.2f} ms | {sum(n) / len(n) / 32000:.1f}s audio",
        flush=True,
    )


print("\n== one process, random 10 s window per file")
read_gcs(paths[0])
for threads in (1, 8, 32):
    run("gcs", read_gcs, paths, threads)
for threads in (1, 8, 32):
    evict(nfs_files)
    run("nfs", read_local, nfs_files, threads)
for threads in (1, 8, 32):
    run("nfs-hot", read_local, nfs_files, threads)
for threads in (1, 8, 32):
    evict(scr_files)
    run("scratch", read_local, scr_files, threads)
shutil.rmtree(SCRATCH_DIR, ignore_errors=True)
shutil.rmtree(NFS_DIR, ignore_errors=True)
print("done")
