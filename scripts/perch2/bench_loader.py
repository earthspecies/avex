"""Training data loader throughput alone (no model): batches/s after warm-up, as built by ``avex train``.

Usage: python scripts/perch2/bench_loader.py CONFIG N_BATCHES [key=value patches as for avex train --patch]
"""

from __future__ import annotations

import sys
import time

import torch

import avex.data.multihead_targets  # noqa: F401 - registers the multihead_targets transform
from avex.configs import RunConfig
from avex.data.dataset import batch_to_torch, build_dataloaders

import os


def main() -> None:
    cfg_path, n = sys.argv[1], int(sys.argv[2])
    patches = tuple(sys.argv[3:])
    config = RunConfig.from_sources(yaml_file=cfg_path, cli_args=patches)
    dev = torch.device("cuda", 0)
    torch.cuda.set_device(0)
    torch.manual_seed(config.seed)
    train_dl, _, _ = build_dataloaders(config, device=dev)
    print(f"patches={patches} num_workers={config.num_workers} steps/epoch={len(train_dl)}", flush=True)
    t0 = time.perf_counter()
    marks = []
    for i, batch in enumerate(train_dl):
        b = batch_to_torch(batch, dev)
        if i % 50 == 0:
            torch.cuda.synchronize()
            marks.append((i, time.perf_counter()))
            if len(marks) > 1:
                (i0, a), (i1, c) = marks[-2], marks[-1]
                print(f"batches {i0}-{i1}: {(i1 - i0) / (c - a):.2f} batches/s (wav {tuple(b['raw_wav'].shape)})", flush=True)
        if i >= n:
            break
    warm = [m for m in marks if m[0] >= 150]
    if len(warm) > 1:
        print(f"STEADY {(warm[-1][0] - warm[0][0]) / (warm[-1][1] - warm[0][1]):.2f} batches/s after batch 150", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
