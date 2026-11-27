# ruff: noqa: DOC201
"""Copy the training audio of a run config from GCS to a mirror directory on shared disk.

Reading a 10 s window from GCS costs ~6 ms of CPU and two HTTPS requests; from the NFS mirror
it costs ~1.5 ms cold and under 1 ms once the node has it in page cache. The mirror keeps the
bucket layout (<mirror>/<bucket>/<blob>), and the loaders use it when AVEX_AUDIO_MIRROR points
at it (falling back to GCS for anything not mirrored).

Usage (on a Slurm CPU node):
    python scripts/perch2/stage_audio_mirror.py <run_config.yml> [--also-val] [--noise] [--mirror DIR]

Only files that are missing are downloaded; safe to re-run and to run for several configs.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool

import numpy as np
import yaml

DEFAULT_MIRROR = os.path.expanduser("~/esp-data-dev/perch2/audio_mirror")


def _download(args: tuple[str, str]) -> int:
    """Download a chunk of files in one process with a thread pool; returns bytes written."""
    import requests

    from avex.data import segment_reader as sr

    mirror, chunk = args[0], args[1]
    sess_local = {}

    def one(p: str) -> int:
        dst = os.path.join(mirror, p[len("gs://") :])
        if os.path.exists(dst):
            return 0
        import threading

        tid = threading.get_ident()
        sess = sess_local.setdefault(tid, requests.Session())
        bucket, _, blob = p[len("gs://") :].partition("/")
        url = f"https://storage.googleapis.com/{bucket}/{urllib.parse.quote(blob, safe='/')}"
        for attempt in range(4):
            try:
                r = sess.get(url, headers={"Authorization": f"Bearer {sr._token()}"}, timeout=300)
                r.raise_for_status()
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                tmp = f"{dst}.{os.getpid()}.{tid}.tmp"
                with open(tmp, "wb") as fh:
                    fh.write(r.content)
                os.replace(tmp, dst)
                return len(r.content)
            except Exception as exc:  # noqa: BLE001
                if attempt == 3:
                    print("FAILED", p, repr(exc)[:120], flush=True)
                time.sleep(2**attempt)
        return 0

    with ThreadPoolExecutor(16) as ex:
        return sum(ex.map(one, chunk))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--also-val", action="store_true")
    ap.add_argument("--noise", action="store_true", help="also mirror the config's noise pool")
    ap.add_argument("--mirror", default=DEFAULT_MIRROR)
    ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args()

    from avex.configs import RunConfig
    from avex.data import dataset as avex_dataset

    raw = yaml.safe_load(open(a.config))
    raw["model_spec"]["device"] = "cpu"
    cfg = RunConfig.model_validate(raw)
    train_ds, val_ds, _ = avex_dataset._build_datasets(cfg.dataset_config, postprocessors=[], label_type=cfg.label_type)

    # Resolve every item's audio path by intercepting the dataset modules' read_audio.
    captured: list[str] = []

    def fake(path, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003, ANN202
        captured.append(str(path))
        return np.zeros(8, dtype=np.float32), 32000

    patched = []
    for name, module in list(sys.modules.items()):
        if module is not None and (name.startswith("alp_data.datasets.") or name.startswith("avex.data.")):
            if hasattr(module, "read_audio"):
                patched.append((module, module.read_audio))
                module.read_audio = fake
    for ds in [train_ds] + ([val_ds] if a.also_val and val_ds is not None else []):
        inner = ds.ds
        for i in range(len(inner)):
            try:
                inner[i]
            except Exception as exc:  # noqa: BLE001
                print("row error", i, repr(exc)[:100])
    for module, orig in patched:
        module.read_audio = orig

    paths = sorted({p for p in captured if p.startswith("gs://")})
    if a.noise:
        extra = cfg.model_spec.audio_config.extra_config or {}
        if extra.get("noise_dirs"):
            paths += avex_dataset._load_noise_pool(extra["noise_dirs"], extra.get("noise_list_cache"))
            paths = sorted(set(paths))
    missing = [p for p in paths if not os.path.exists(os.path.join(a.mirror, p[len("gs://") :]))]
    print(f"{len(paths)} files referenced; {len(missing)} to download into {a.mirror}", flush=True)
    if not missing:
        return
    chunks = [(a.mirror, missing[i :: a.procs * 8]) for i in range(a.procs * 8)]
    t0 = time.time()
    done = 0
    with Pool(a.procs) as pool:
        for k, n in enumerate(pool.imap_unordered(_download, chunks)):
            done += n
            if (k + 1) % 8 == 0:
                dt = time.time() - t0
                print(f"  {k + 1}/{len(chunks)} chunks, {done / 1e9:.1f} GB, {done / 1e6 / dt:.0f} MB/s", flush=True)
    dt = time.time() - t0
    print(f"mirrored {done / 1e9:.1f} GB in {dt:.0f}s ({done / 1e6 / dt:.0f} MB/s)")
    left = [p for p in paths if not os.path.exists(os.path.join(a.mirror, p[len("gs://") :]))]
    print(f"missing after staging: {len(left)}")


if __name__ == "__main__":
    main()
