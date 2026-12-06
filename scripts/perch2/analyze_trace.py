# ruff: noqa: E501
"""Summarise a torch.profiler Chrome trace written by AVEX_PROFILE (avex.training.step_timing).

Prints: window wall time, GPU busy time (union of kernel intervals), idle fraction, kernel time inside each
``ph:*`` range (forward parts), and kernel time by category (NCCL, optimiser, cuDNN conv, GEMM, Triton, other).

Usage: python scripts/perch2/analyze_trace.py TRACE.json [n_steps]
"""

from __future__ import annotations

import json
import re
import sys
from collections import defaultdict


def main() -> None:
    path = sys.argv[1]
    n_steps = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    with open(path) as f:
        tr = json.load(f)
    ev = tr["traceEvents"] if isinstance(tr, dict) else tr
    kernels = [e for e in ev if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset") and "dur" in e]
    ann = [e for e in ev if e.get("cat") == "gpu_user_annotation" and str(e.get("name", "")).startswith("ph:")]
    cpu_ann = [e for e in ev if e.get("cat") == "user_annotation" and str(e.get("name", "")).startswith("ph:")]
    if not kernels:
        print("no kernels")
        return
    t0 = min(k["ts"] for k in kernels)
    t1 = max(k["ts"] + k["dur"] for k in kernels)
    wall = (t1 - t0) / 1e3
    # union of kernel intervals (all streams)
    iv = sorted((k["ts"], k["ts"] + k["dur"]) for k in kernels)
    busy = 0.0
    cs, ce = iv[0]
    for s, e in iv[1:]:
        if s > ce:
            busy += ce - cs
            cs, ce = s, e
        else:
            ce = max(ce, e)
    busy += ce - cs
    busy /= 1e3
    # union excluding NCCL (compute only)
    comp = sorted((k["ts"], k["ts"] + k["dur"]) for k in kernels if "nccl" not in k["name"].lower())
    cbusy = 0.0
    if comp:
        cs, ce = comp[0]
        for s, e in comp[1:]:
            if s > ce:
                cbusy += ce - cs
                cs, ce = s, e
            else:
                ce = max(ce, e)
        cbusy += ce - cs
        cbusy /= 1e3
    print(f"trace {path}")
    print(f"window {wall:.1f} ms over {n_steps} steps = {wall / n_steps:.1f} ms/step")
    print(f"GPU busy (any kernel) {busy / n_steps:.1f} ms/step ({100 * busy / wall:.0f}%), compute kernels {cbusy / n_steps:.1f} ms/step, idle {(wall - busy) / n_steps:.1f} ms/step")

    # kernel time inside each annotated range (GPU-side annotation intervals)
    by_range = defaultdict(float)
    span_range = defaultdict(float)
    ks = sorted(kernels, key=lambda k: k["ts"])
    starts = [k["ts"] for k in ks]
    import bisect

    for a in ann:
        s, e = a["ts"], a["ts"] + a["dur"]
        span_range[a["name"]] += a["dur"]
        i = bisect.bisect_left(starts, s)
        while i < len(ks) and ks[i]["ts"] < e:
            by_range[a["name"]] += ks[i]["dur"]
            i += 1
    print("\n== forward parts (GPU kernel time inside each range; ranges nest: model_forward contains frontend/backbone/heads)")
    for name in sorted(by_range):
        print(f"  {name:28s} kernels {by_range[name] / 1e3 / n_steps:8.2f} ms/step   span {span_range[name] / 1e3 / n_steps:8.2f} ms/step")
    cpu_span = defaultdict(float)
    for a in cpu_ann:
        cpu_span[a["name"]] += a["dur"]
    print("\n== host (CPU) time inside each range")
    for name in sorted(cpu_span):
        print(f"  {name:28s} {cpu_span[name] / 1e3 / n_steps:8.2f} ms/step")

    cats = defaultdict(float)
    top = defaultdict(float)
    for k in kernels:
        n = k["name"]
        low = n.lower()
        if "nccl" in low:
            c = "nccl"
        elif "adam" in low or "multi_tensor" in low or "foreach" in low:
            c = "optimizer/foreach"
        elif k.get("cat") != "kernel":
            c = "memcpy/memset"
        elif re.search(r"triton", low):
            c = "triton (compiled)"
        elif re.search(r"conv|cudnn|implicit_gemm|sm90_xmma|depthwise|dgrad|wgrad", low):
            c = "conv/cudnn"
        elif re.search(r"gemm|cutlass|ampere|sm80|sm90|nvjet|cublas", low):
            c = "gemm"
        elif "softmax" in low or "reduce" in low:
            c = "softmax/reduce"
        else:
            c = "elementwise/other"
        cats[c] += k["dur"]
        top[n[:110]] += k["dur"]
    print("\n== kernel time by category (ms/step; streams may overlap)")
    for c, v in sorted(cats.items(), key=lambda x: -x[1]):
        print(f"  {c:22s} {v / 1e3 / n_steps:8.2f}")
    print("\n== top 30 kernels (ms/step)")
    for n, v in sorted(top.items(), key=lambda x: -x[1])[:30]:
        print(f"  {v / 1e3 / n_steps:8.2f}  {n}")


if __name__ == "__main__":
    main()


def host_summary(path: str, n_steps: int) -> None:
    """CUDA runtime calls and the longest host ops inside ph:backbone (where host time goes)."""
    with open(path) as f:
        tr = json.load(f)
    ev = tr["traceEvents"] if isinstance(tr, dict) else tr
    rt = defaultdict(lambda: [0.0, 0])
    for e in ev:
        if e.get("cat") == "cuda_runtime" and "dur" in e:
            r = rt[e["name"]]
            r[0] += e["dur"]
            r[1] += 1
    print("\n== CUDA runtime calls on the host (ms/step, calls/step)")
    for n, (d, c) in sorted(rt.items(), key=lambda x: -x[1][0])[:15]:
        print(f"  {d / 1e3 / n_steps:8.2f}  {c / n_steps:7.0f}  {n}")
    bb = [e for e in ev if e.get("cat") == "user_annotation" and e.get("name") == "ph:backbone"]
    ops = defaultdict(lambda: [0.0, 0])
    for b in bb:
        s, t = b["ts"], b["ts"] + b["dur"]
        for e in ev:
            if e.get("cat") in ("cpu_op", "python_function", "cuda_runtime") and "dur" in e and s <= e["ts"] < t and e.get("tid") == b.get("tid"):
                o = ops[e["name"][:90]]
                o[0] += e["dur"]
                o[1] += 1
    print("\n== host ops inside ph:backbone (inclusive ms/step, calls/step)")
    for n, (d, c) in sorted(ops.items(), key=lambda x: -x[1][0])[:25]:
        print(f"  {d / 1e3 / n_steps:8.2f}  {c / n_steps:7.0f}  {n}")
    # host gaps on the training thread: time not covered by any cpu_op (Python overhead / waiting)


if __name__ == "__main__" and len(sys.argv) > 3 and sys.argv[3] == "host":
    host_summary(sys.argv[1], int(sys.argv[2]))
