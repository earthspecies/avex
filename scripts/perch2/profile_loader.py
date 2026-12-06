"""cProfile of the training data pipeline in one process (num_workers=0): where a loader worker's CPU goes.

Usage: python scripts/perch2/profile_loader.py CONFIG N_BATCHES
"""

from __future__ import annotations

import cProfile
import io
import os
import pstats
import sys
import time

import torch

import avex.data.multihead_targets  # noqa: F401
from avex.configs import RunConfig
from avex.data.dataset import build_dataloaders


def main() -> None:
    cfg_path, n = sys.argv[1], int(sys.argv[2])
    config = RunConfig.from_sources(yaml_file=cfg_path, cli_args=("num_workers=0",))
    torch.manual_seed(config.seed)
    train_dl, _, _ = build_dataloaders(config, device=torch.device("cpu"))
    it = iter(train_dl)
    next(it)  # warm-up
    pr = cProfile.Profile()
    t = time.perf_counter()
    c0 = time.process_time()
    pr.enable()
    for _ in range(n):
        b = next(it)
    pr.disable()
    wall, cpu = time.perf_counter() - t, time.process_time() - c0
    nclip = n * int(b["raw_wav"].shape[0]) if hasattr(b["raw_wav"], "shape") else n
    print(f"{n} batches: wall {wall:.1f}s, process CPU {cpu:.1f}s ({1e3 * cpu / nclip:.1f} ms CPU per clip, all threads)")
    s = io.StringIO()
    pstats.Stats(pr, stream=s).sort_stats("cumulative").print_stats(45)
    print(s.getvalue())
    s = io.StringIO()
    pstats.Stats(pr, stream=s).sort_stats("tottime").print_stats(30)
    print(s.getvalue())
    os._exit(0)


if __name__ == "__main__":
    main()
