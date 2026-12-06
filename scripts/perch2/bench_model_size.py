#!/usr/bin/env python3
"""Size / FLOPs / throughput / latency of a multi-head model built from a finished run's config.

    python scripts/perch2/bench_model_size.py RUN_DIR --label NAME [--gpu] [--cpu-threads 1,4,8]

* Parameters: backbone, linear heads, prototype head, source head (training only).
* GFLOPs (torch FlopCounter, eval mode, batch 1): inference model = backbone + linear heads (no source head),
  with and without the prototype head; for a 5 s clip and a 10 s crop. The mel front end (FFT) is not counted.
* --gpu: H100 inference throughput (bf16 autocast, eager and torch.compile) at batch 256 x 5 s and 128 x 10 s,
  and training throughput (full training model incl. source + prototype heads, bf16 autocast, fused Adam,
  compiled backbone as in training) with peak memory.
* --cpu-threads: CPU latency per 5 s clip (batch 1, fp32, eval) per thread count, and peak RSS.
Prints one JSON line per measurement prefixed with "BENCH ".
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import statistics
import time

import torch
import torch.nn.functional as F
import yaml

import avex.data.multihead_targets  # noqa: F401 - registers the multihead_targets transform for RunConfig
from avex.configs import RunConfig
from avex.models.get_model import get_model

SR = 32000


def build(run_dir: str, device: str, *, sources: bool, protos: bool, compile_backbone: bool) -> torch.nn.Module:
    if not os.path.exists(os.path.join(run_dir, "config.yml")):
        run_dir = os.path.join(run_dir, sorted(d for d in os.listdir(run_dir) if os.path.exists(os.path.join(run_dir, d, "config.yml")))[-1])
    raw = yaml.safe_load(open(os.path.join(run_dir, "config.yml")))
    raw["model_spec"]["device"] = device
    raw["model_spec"]["pretrained"] = False
    mh = raw["model_spec"]["extra_config"]["multihead"]
    mh["compile_backbone"] = compile_backbone
    if not sources:
        mh["num_sources"] = 0
        mh["source_head"] = False
    if not protos:
        mh["num_prototypes"] = 0
    cfg = RunConfig.model_validate(raw)
    return get_model(cfg.model_spec, num_classes=int(mh["head_sizes"]["species"]))


def emit(**kw: object) -> None:
    print("BENCH " + json.dumps(kw), flush=True)


def param_counts(m: torch.nn.Module) -> dict:
    groups = {"backbone": 0, "linear_heads": 0, "proto": 0, "source": 0, "other": 0}
    for n, p in m.named_parameters():
        if n.startswith(("encoder.", "frontend.", "model.")):
            groups["backbone"] += p.numel()
        elif n.startswith("heads."):
            groups["linear_heads"] += p.numel()
        elif n.startswith(("prototypes", "proto_")):
            groups["proto"] += p.numel()
        elif n.startswith("source_"):
            groups["source"] += p.numel()
        else:
            groups["other"] += p.numel()
    groups["inference_no_proto"] = groups["backbone"] + groups["linear_heads"]
    groups["inference_with_proto"] = groups["inference_no_proto"] + groups["proto"]
    groups["training_total"] = sum(v for k, v in groups.items() if k in ("backbone", "linear_heads", "proto", "source", "other"))
    return groups


def flops(m: torch.nn.Module, seconds: int, device: str) -> float:
    from torch.utils.flop_counter import FlopCounterMode

    x = torch.randn(1, seconds * SR, device=device) * 0.1
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        m(x)
    return fc.get_total_flops() / 1e9


def sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def gpu_bench(run_dir: str, label: str) -> None:
    dev = "cuda"
    for comp in (False, True):
        m = build(run_dir, dev, sources=False, protos=True, compile_backbone=comp).eval()
        for bs, sec in ((256, 5), (128, 10)):
            x = torch.randn(bs, sec * SR, device=dev) * 0.1
            torch.cuda.reset_peak_memory_stats()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                for _ in range(5):
                    m(x)
                sync()
                t = time.perf_counter()
                n = 20
                for _ in range(n):
                    m(x)
                sync()
            dt = (time.perf_counter() - t) / n
            emit(label=label, test="gpu_infer", compiled=comp, batch=bs, seconds=sec, batches_per_s=1 / dt,
                 clips_per_s=bs / dt, audio_s_per_s=bs * sec / dt, peak_mem_gb=torch.cuda.max_memory_allocated() / 1e9)
        del m
        torch.cuda.empty_cache()

    m = build(run_dir, dev, sources=True, protos=True, compile_backbone=True).train()
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=1e-4, fused=True)
    n_sp, n_src = m.head_sizes["species"], m.num_sources
    for bs, sec in ((256, 5), (128, 10)):
        x = torch.randn(bs, sec * SR, device=dev) * 0.1
        y = torch.zeros(bs, n_sp, device=dev)
        y[torch.arange(bs), torch.randint(0, n_sp, (bs,))] = 1
        src = torch.randint(0, n_src, (bs,), device=dev)
        torch.cuda.reset_peak_memory_stats()

        def step() -> None:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = m(x)
                loss = F.binary_cross_entropy_with_logits(out["species"].float(), y, reduction="sum") / bs
                loss = loss + F.binary_cross_entropy_with_logits(out["proto"].float(), y, reduction="sum") / bs
                loss = loss + 0.11 * F.cross_entropy(out["source"].float(), src)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

        for _ in range(8):
            step()
        sync()
        t = time.perf_counter()
        n = 20
        for _ in range(n):
            step()
        sync()
        dt = (time.perf_counter() - t) / n
        emit(label=label, test="gpu_train", batch=bs, seconds=sec, steps_per_s=1 / dt, clips_per_s=bs / dt,
             peak_mem_gb=torch.cuda.max_memory_allocated() / 1e9)


def cpu_bench(run_dir: str, label: str, threads: list[int]) -> None:
    m = build(run_dir, "cpu", sources=False, protos=False, compile_backbone=False).eval()
    x = torch.randn(1, 5 * SR) * 0.1
    for nt in threads:
        torch.set_num_threads(nt)
        with torch.no_grad():
            for _ in range(3):
                m(x)
            ts = []
            for _ in range(15):
                t = time.perf_counter()
                m(x)
                ts.append(time.perf_counter() - t)
        emit(label=label, test="cpu_latency_5s", threads=nt, median_ms=1000 * statistics.median(ts),
             p90_ms=1000 * sorted(ts)[int(0.9 * len(ts))],
             peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    # batch of 8 clips with all threads: throughput-oriented CPU number
    torch.set_num_threads(max(threads))
    xb = torch.randn(8, 5 * SR) * 0.1
    with torch.no_grad():
        m(xb)
        t = time.perf_counter()
        for _ in range(3):
            m(xb)
    dt = (time.perf_counter() - t) / 3
    emit(label=label, test="cpu_batch8_5s", threads=max(threads), clips_per_s=8 / dt,
         peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--label", required=True)
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--cpu-threads", default="")
    a = ap.parse_args()
    if a.cpu_threads:  # first, so that the peak RSS is that of the inference model alone
        cpu_bench(a.run_dir, a.label, [int(t) for t in a.cpu_threads.split(",")])
    if not a.gpu:
        return
    dev = "cuda"
    full = build(a.run_dir, "cpu", sources=True, protos=True, compile_backbone=False)
    emit(label=a.label, test="params", **param_counts(full), head_sizes=full.head_sizes, num_sources=full.num_sources)
    del full
    for protos in (False, True):
        m = build(a.run_dir, dev, sources=False, protos=protos, compile_backbone=False).eval()
        for sec in (5, 10):
            emit(label=a.label, test="gflops", seconds=sec, proto_head=protos, gflops=flops(m, sec, dev))
        del m
    gpu_bench(a.run_dir, a.label)


if __name__ == "__main__":
    main()
