# ruff: noqa: B023, E501
"""Per-part GPU time of one multi-head training step on synthetic audio (no data loading).

Builds the model from a run config (head sizes given on the command line), then times with CUDA syncs:
front end, backbone fwd+bwd, each head fwd+bwd with its loss, the optimiser step, and the full strategy
step (mixup + forward + losses + backward + fused Adam with GradScaler, as in avex.training.train).

Usage: python scripts/perch2/bench_parts.py CONFIG --species 1536 --sources 190181 --fine 6144 --batch 256 --secs 5
       [--patch key=value ...]  (dotted keys under model_spec.extra_config.multihead, YAML values)
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch
import torch.nn.functional as F
import yaml

import avex.data.dataset  # noqa: F401 - registers the data transforms (multihead_targets, parse_json_list)
import avex.data.multihead_targets  # noqa: F401
from avex.configs import RunConfig
from avex.models.get_model import get_model
from avex.training.multihead_strategy import MultiHeadSettings, MultiHeadStrategy
from avex.training.optimisers import get_optimizer

ap = argparse.ArgumentParser()
ap.add_argument("config")
ap.add_argument("--species", type=int, default=1536)
ap.add_argument("--sources", type=int, default=190181)
ap.add_argument("--fine", type=int, default=0)
ap.add_argument("--audioset", type=int, default=0)
ap.add_argument("--batch", type=int, default=256)
ap.add_argument("--secs", type=int, default=5)
ap.add_argument("--patch", action="append", default=[])
ap.add_argument("--parts", type=int, default=1)
ap.add_argument("--compile-mode", default=None, help="recompile the B3 backbone with this torch.compile mode")
ap.add_argument("--compile-heads", type=int, default=0, help="torch.compile prototype_logits / orthogonality_loss")
ap.add_argument("--record-losses", type=int, default=0, help="only run N seeded steps and print each step's losses")
ap.add_argument("--alt-secs", type=int, default=0, help="alternate with a second crop length (batch scaled)")
args = ap.parse_args()

dev = torch.device("cuda")
torch.manual_seed(0)
print(torch.__version__, torch.cuda.get_device_name(0), flush=True)
raw = yaml.safe_load(open(args.config))
mh = raw["model_spec"].setdefault("extra_config", {}).setdefault("multihead", {})
for p in args.patch:
    k, v = p.split("=", 1)
    d = mh
    ks = k.split(".")
    for kk in ks[:-1]:
        d = d.setdefault(kk, {})
    d[ks[-1]] = yaml.safe_load(v)
mh["head_sizes"] = {"species": args.species, "audioset": args.audioset, "calltype": 14, "lifestage": 3, "fine": args.fine}
mh["num_sources"] = args.sources
raw["model_spec"]["device"] = "cuda"
cfg = RunConfig.model_validate(raw)
model = get_model(cfg.model_spec, num_classes=args.species).to(dev)
model.train()
if args.compile_mode and hasattr(model, "model"):
    object.__setattr__(model, "_compiled_features", torch.compile(model.model.features, mode=args.compile_mode))
    print("backbone compile mode", args.compile_mode, flush=True)
if args.compile_heads:
    object.__setattr__(model, "prototype_logits", torch.compile(model.prototype_logits))
    object.__setattr__(model, "orthogonality_loss", torch.compile(model.orthogonality_loss))
    print("heads compiled", flush=True)
opt = get_optimizer(model.parameters(), cfg.training_params, fused=bool(mh.get("fused_adam", False)))
scaler = torch.amp.GradScaler("cuda")
strategy = MultiHeadStrategy(None, dev, MultiHeadSettings.from_dict(mh))
print("params %.1fM" % (sum(p.numel() for p in model.parameters()) / 1e6), "patch", args.patch, flush=True)

B, T = args.batch, args.secs * 32000
g = torch.Generator().manual_seed(0)
batch = {
    "raw_wav": (torch.randn(B, T, generator=g) * 0.1).to(dev),
    "mh_species": torch.randint(0, args.species, (B,), generator=g).to(dev),
    "mh_species_set": torch.cat([torch.randint(0, args.species, (B, 1), generator=g), torch.full((B, 4), -1)], 1).to(dev),
    "mh_lifestage": torch.randint(-1, 3, (B,), generator=g).to(dev),
    "mh_source": torch.randint(0, max(1, args.sources), (B,), generator=g).to(dev),
    "mh_calltype": (torch.rand(B, 14, generator=g) < 0.1).float().to(dev),
}
if args.fine:
    batch["mh_fine"] = torch.randint(-1, args.fine, (B,), generator=g).to(dev)
if args.audioset:
    batch["mh_audioset"] = torch.zeros(B, args.audioset, device=dev)


def sync_time(fn, n: int = 10, warm: int = 4) -> float:  # noqa: ANN001
    ts = []
    for i in range(n + warm):
        torch.cuda.synchronize()
        t = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        if i >= warm:
            ts.append(time.perf_counter() - t)
    return float(np.median(ts)) * 1e3


def full_step() -> None:
    with torch.autocast("cuda", dtype=torch.bfloat16):
        res = strategy.forward(model, batch)
    opt.zero_grad()
    scaler.scale(res.loss).backward()
    scaler.step(opt)
    scaler.update()


if args.record_losses:
    # Equivalence check: identical seeds, inputs and step sequence; print total and per-head losses per step.
    bat = [batch]
    if args.alt_secs:
        nb = B * args.secs // args.alt_secs
        b2 = {k: v[:nb] for k, v in batch.items()}
        b2["raw_wav"] = (torch.randn(nb, args.alt_secs * 32000, generator=torch.Generator().manual_seed(1)) * 0.1).to(dev)
        bat.append(b2)
    torch.manual_seed(123)
    torch.cuda.manual_seed_all(123)
    for i in range(args.record_losses):
        batch = bat[i % len(bat)]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            res = strategy.forward(model, batch)
        opt.zero_grad()
        scaler.scale(res.loss).backward()
        scaler.step(opt)
        scaler.update()
        m = {k: float(v) for k, v in res.additional_metrics.items() if k.startswith("loss_")}
        print(f"LOSS step {i + 1:3d} total {float(res.loss):.6f} " + " ".join(f"{k[5:]}={v:.5f}" for k, v in sorted(m.items())), flush=True)
    import os

    os._exit(0)

t_full = sync_time(full_step, n=15, warm=8)
print(f"FULL STEP (B={B}, {args.secs}s)          {t_full:7.1f} ms", flush=True)

batches = [batch]
if args.alt_secs:
    b2 = {k: v for k, v in batch.items()}
    nb = B * args.secs // args.alt_secs
    for k, v in batch.items():
        b2[k] = v[:nb]
    b2["raw_wav"] = (torch.randn(nb, args.alt_secs * 32000, generator=g) * 0.1).to(dev)
    batches.append(b2)


def pipelined(n: int = 30) -> float:
    """Back-to-back steps without host syncs between them (what a sync-free training loop sees)."""
    global batch
    for i in range(6):
        batch = batches[i % len(batches)]
        full_step()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for i in range(n):
        batch = batches[i % len(batches)]
        full_step()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / n * 1e3


print(f"PIPELINED step (no syncs between steps, {len(batches)} shape(s)) {pipelined():7.1f} ms", flush=True)


def host_issue(n: int = 3) -> None:
    """Host time to issue one step while the GPU is busy (no host waits unless the launch queue fills),
    and the number of kernel / CUDA-graph launches per step."""
    global batch
    ts = []
    for i in range(n):
        batch = batches[i % len(batches)]
        torch.cuda.synchronize()
        torch.cuda._sleep(int(2e9))  # ~1 s of GPU spin so the host runs ahead
        t = time.perf_counter()
        full_step()
        ts.append(time.perf_counter() - t)
        torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
        full_step()
        torch.cuda.synchronize()
    cnt = {e.key: e.count for e in prof.key_averages() if e.key in ("cudaLaunchKernel", "cudaLaunchKernelExC", "cudaGraphLaunch", "cuLaunchKernel", "cuLaunchKernelEx")}
    print(f"HOST issue time per step (GPU busy) {1e3 * float(np.median(ts)):7.1f} ms; launches {cnt}", flush=True)


host_issue()


def list_syncs() -> None:
    """Every host<->GPU synchronisation inside one training step (torch.cuda.set_sync_debug_mode)."""
    import traceback
    import warnings

    torch.cuda.synchronize()
    stacks = []
    orig = warnings.showwarning

    def show(message, category, filename, lineno, file=None, line=None):  # noqa: ANN001, ANN202
        if "synchroniz" in str(message):
            fr = [f for f in traceback.extract_stack()[:-1] if "warnings" not in f.filename]
            stacks.append(" <- ".join(f"{f.filename.split('/')[-1]}:{f.lineno}({f.name})" for f in fr[-6:][::-1]))

    warnings.showwarning = show
    with warnings.catch_warnings():
        warnings.simplefilter("always")
        warnings.showwarning = show
        torch.cuda.set_sync_debug_mode(1)
        try:
            full_step()
        finally:
            torch.cuda.set_sync_debug_mode(0)
    warnings.showwarning = orig
    print(f"SYNCS per step: {len(stacks)}", flush=True)
    for st in stacks:
        print(f"  SYNC {st}", flush=True)


list_syncs()
batch = batches[0]

if args.parts:
    core = model
    with torch.autocast("cuda", dtype=torch.bfloat16):
        wav = batch["raw_wav"]
        print(f"front end                       {sync_time(lambda: core.process_audio(wav)) if hasattr(core, 'process_audio') else float('nan'):7.1f}")
        with torch.no_grad():
            out = core(wav)
        feats_shape = None

    def fwd_bwd(fn) -> None:  # noqa: ANN001
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = fn()
        loss.backward()

    print(f"model fwd only (no grad)        {sync_time(lambda: torch.no_grad()(core)(wav)):7.1f}")
    print(f"model fwd+bwd (sum of outputs)  {sync_time(lambda: fwd_bwd(lambda: sum(v.float().mean() for k, v in core(wav).items()))):7.1f}")
    emb = out["embedding"].detach().float()
    if hasattr(core, "model"):
        spec = core.process_audio(wav).contiguous(memory_format=torch.channels_last)
        feat_fn = core._compiled_features or core.model.features
        print(f"backbone fwd+bwd                {sync_time(lambda: fwd_bwd(lambda: feat_fn(spec).float().mean())):7.1f}")
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            feats = feat_fn(spec).detach()
    else:
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            feats, _ = core.encode(wav)
        feats = feats.detach()
    tgt = batch["mh_species"]
    if getattr(core, "has_proto", False):
        print(f"proto head fwd+bwd (+CE)        {sync_time(lambda: fwd_bwd(lambda: F.cross_entropy(core.prototype_logits(feats).float(), tgt))):7.1f}")
        print(f"orthogonality fwd+bwd           {sync_time(lambda: fwd_bwd(core.orthogonality_loss)):7.1f}")
    print(f"species head fwd+bwd (BCE)      {sync_time(lambda: fwd_bwd(lambda: F.binary_cross_entropy_with_logits(core.heads['species'](emb).float(), F.one_hot(tgt, args.species).float()))):7.1f}")
    if args.sources:
        src = batch["mh_source"]
        print(f"source head fwd+bwd (CE)        {sync_time(lambda: fwd_bwd(lambda: F.cross_entropy(core.source_out(core.source_proj(emb)).float(), src))):7.1f}")
    if args.fine:
        print(f"fine head fwd+bwd (CE)          {sync_time(lambda: fwd_bwd(lambda: F.cross_entropy(core.heads['fine'](emb).float(), batch['mh_fine'].clamp_min(0)))):7.1f}")
    full_step()
    print(f"optimizer step (scaler+Adam)    {sync_time(lambda: (scaler.step(opt), scaler.update())):7.1f}")
    print(f"FULL STEP again                 {sync_time(full_step, n=15, warm=4):7.1f}")
print("peak mem %.1f GB" % (torch.cuda.max_memory_allocated() / 1e9))
