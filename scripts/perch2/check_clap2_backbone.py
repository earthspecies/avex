# ruff: noqa: E501, T201
"""Check avex/models/clap2_multihead.py against OpenCLIP CLAP2 on real audio, then benchmark training steps.

1. Parity (fp32 and bf16): for 5 s and 10 s clips of real recordings (the BEANS-Zero unseen eval windows),
   the multi-head backbone's batched GPU patchify must equal the official per-clip OpenCLIP transform, and
   ``normalize(audio.proj(embedding))`` (the backbone's attention-pooled embedding through CLAP2's own
   projection MLP) must equal ``open_clip_model.encode_audio(official patches, normalize=True)``.
2. Training-step benchmark on one GPU: forward + backward + fused Adam step, bf16 autocast, with the 1,536-species
   fast-tier heads (species 1536, call type 14, life stage 3, 190,181 sources), at 256 x 5 s and 128 x 10 s
   (the two batch shapes of a run with train_target_length_choices [5, 10] + scale_batch_with_length), for the
   CLAP2 sizes (with / without grad checkpointing, with torch.compile as the runs use) and for the B3 and
   XenoMAE multi-head models built from their fast-benchmark configs.

Usage: python scripts/perch2/check_clap2_backbone.py [parity] [bench] [sizes=small,medium,large]
"""

from __future__ import annotations

import gc
import os
import sys
import time
import traceback

import numpy as np
import torch
import torch.nn.functional as F
import yaml

SR = 32000
dev = torch.device("cuda")
args = sys.argv[1:] or ["parity", "bench"]
sizes = next((a.split("=", 1)[1].split(",") for a in args if a.startswith("sizes=")), ["small", "medium", "large"])
HEADS = {"species": 1536, "calltype": 14, "lifestage": 3}
N_SOURCES = 190181
torch.backends.cuda.matmul.allow_tf32 = False  # exact fp32 parity
torch.backends.cudnn.allow_tf32 = False


def real_clips(n: int, seconds: int) -> torch.Tensor:
    """``n`` real clips of ``seconds`` (5 s eval windows; 10 s = two consecutive windows), loudest first."""
    win = np.load(os.path.expanduser("~/esp-data-dev/perch2/eval_cache/beans_zero_unseen_32000_160000.npy"), mmap_mode="r")
    k = seconds // 5
    cand = list(range(0, min(len(win) - k, 4000), 37))
    rms = [float(np.sqrt(np.mean(np.asarray(win[i], dtype=np.float32) ** 2))) for i in cand]
    picks = [cand[j] for j in np.argsort(rms)[::-1][: n * 3 : 3]]
    clips = [np.concatenate([np.asarray(win[i + j], dtype=np.float32) for j in range(k)]) / 32767.0 for i in picks]
    return torch.from_numpy(np.stack(clips))


def parity(size: str) -> None:
    import open_clip

    from avex.models.clap2_multihead import Model as Clap2MultiHead

    repo = f"laion/clap2-{size}-audioxl-s1B"
    print(f"\n===== PARITY {repo}")
    full, pre = open_clip.create_model_from_pretrained(f"hf-hub:{repo}")
    full = full.to(dev).eval()
    patchify = pre()
    m = Clap2MultiHead(device="cuda", head_sizes={"species": 10}, clap2={"model_id": repo, "pool": "map"}).eval()
    n_enc = sum(p.numel() for p in m.vit.parameters())
    print(f"encoder params {n_enc / 1e6:.2f}M dim {m.feat_dim} depth {m.depth}")
    for secs in (5, 10):
        wav = real_clips(8, secs)
        with torch.no_grad():
            off = [patchify((w[None], SR)) for w in wav]
            off_p = torch.stack([o["patches"] for o in off]).to(dev)
            ref = full.encode_audio({k: torch.stack([o[k] for o in off]).to(dev) for k in off[0]}, normalize=True)
            ref1 = torch.cat([full.encode_audio({k: v[None].to(dev) for k, v in o.items()}, normalize=True) for o in off])
            ours_p = m.patchify(wav.to(dev))
            feats, emb = m.encode(wav.to(dev))
            ours = F.normalize(full.audio.proj(emb), dim=-1)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ref_bf = full.encode_audio({k: torch.stack([o[k] for o in off]).to(dev) for k in off[0]}, normalize=True).float()
                _, emb_bf = m.encode(wav.to(dev))
                ours_bf = F.normalize(full.audio.proj(emb_bf.float()), dim=-1)
        cos = F.cosine_similarity(ours, ref)
        print(f"{secs}s: patches {tuple(ours_p.shape)} spatial map {tuple(feats.shape)} | patch max|diff| {(ours_p - off_p).abs().max().item():.2e} "
              f"(mel range {off_p.min().item():.1f}..{off_p.max().item():.1f} dB)")
        print(f"   PARITY fp32: cos(ours, official) min {cos.min().item():.7f} | max|diff| {(ours - ref).abs().max().item():.2e} "
              f"| official batched vs per-clip max|diff| {(ref - ref1).abs().max().item():.2e}")
        print(f"   PARITY bf16: cos(ours, official) min {F.cosine_similarity(ours_bf, ref_bf).min().item():.5f} "
              f"| cos(ours bf16, official fp32) min {F.cosine_similarity(ours_bf, ref).min().item():.5f}")
        print(f"   distinct clips: mean off-diagonal cos {((ref @ ref.T).sum() - ref.shape[0]).item() / (ref.shape[0] * (ref.shape[0] - 1)):.3f}")
    del full, m
    gc.collect()
    torch.cuda.empty_cache()


def build(kind: str, **clap2):  # noqa: ANN003, ANN201
    if kind == "clap2":
        from avex.models.clap2_multihead import Model as Clap2MultiHead

        cc = {"layer_decay": 0.85, "backbone_lr_scale": 1.0, "drop_path": 0.1, "species_pool": "lme"} | clap2
        compile_bb = cc.pop("compile", False)
        return Clap2MultiHead(device="cuda", head_sizes=HEADS, num_sources=N_SOURCES, dropout=0.2,
                              compile_backbone=compile_bb, species_bias_init=-7.3, clap2=cc)
    from avex.configs import ModelSpec
    from avex.models.get_model import get_model

    path = {"b3": "configs/run_configs/perch2/fast/U_base_s1.yml", "xenomae": "configs/run_configs/perch2/fast/X_U_ld85_src1.yml"}[kind]
    raw = yaml.safe_load(open(path))
    mh = raw["model_spec"]["extra_config"]["multihead"]
    mh.update(head_sizes=HEADS, num_sources=N_SOURCES)
    spec = ModelSpec.model_validate(raw["model_spec"])
    return get_model(spec, num_classes=HEADS["species"]).to(dev)


def bench(name: str, model, steps: int = 12, warm: int = 6) -> None:  # noqa: ANN001
    model.train()
    from avex.training.optimisers import get_optimizer  # noqa: F401  (lr_scale groups are irrelevant for speed)

    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-5, fused=True)
    for bsz, secs in ((256, 5), (128, 10)):
        try:
            torch.cuda.reset_peak_memory_stats()
            x = torch.randn(bsz, secs * SR, device=dev) * 0.1

            def step() -> None:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = model(x)
                    loss = sum(v.float().mean() for k, v in out.items() if k != "embedding") + out["embedding"].float().pow(2).mean()
                loss.backward()
                opt.step()
                opt.zero_grad(set_to_none=True)

            t_c = time.time()
            for _ in range(warm):
                step()
            torch.cuda.synchronize()
            t_c = time.time() - t_c
            t0 = time.time()
            for _ in range(steps):
                step()
            torch.cuda.synchronize()
            dt = (time.time() - t0) / steps
            print(f"BENCH {name:34s} {bsz:3d} x {secs:2d}s: {1 / dt:5.2f} steps/s ({bsz / dt:6.0f} clips/s) | peak {torch.cuda.max_memory_allocated() / 2**30:5.1f} GiB | warm-up {t_c:5.0f} s", flush=True)
        except torch.OutOfMemoryError:
            print(f"BENCH {name:34s} {bsz:3d} x {secs:2d}s: OOM", flush=True)
            opt.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.empty_cache()
    del opt


if "parity" in args:
    for s in sizes:
        try:
            parity(s)
        except Exception:  # noqa: BLE001
            traceback.print_exc()

if "bench" in args:
    print(f"\nGPU {torch.cuda.get_device_name()} torch {torch.__version__}")
    runs = [] if "nobase" in args else [("b3", {}), ("xenomae", {})]
    for s in [] if "baseonly" in args else sizes:
        mid = f"laion/clap2-{s}-audioxl-s1B"
        runs += [(f"clap2_{s}", {"model_id": mid}), (f"clap2_{s}+compile", {"model_id": mid, "compile": True}),
                 (f"clap2_{s}+gradckpt", {"model_id": mid, "grad_ckpt": True})]
    for name, kw in runs:
        try:
            m = build("clap2" if name.startswith("clap2") else name, **kw)
            bench(name, m)
            del m
        except Exception:  # noqa: BLE001
            traceback.print_exc()
        gc.collect()
        torch.cuda.empty_cache()
print("CHECK DONE")
