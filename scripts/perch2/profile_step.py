# ruff: noqa: B023, E501, F821
"""Profile one multi-head training step on synthetic audio and try GPU-side speed-ups.

Reports the time of each part of a step, then full-step times for a set of variants
(cudnn.benchmark, fused Adam, torch.compile of the backbone, cheaper prototype head).
"""

from __future__ import annotations

import itertools
import time

import numpy as np
import torch
import torch.nn.functional as F

from avex.configs import AudioConfig
from avex.models.efficientnet_multihead import Model
from avex.training.multihead_strategy import MultiHeadSettings, MultiHeadStrategy

dev = torch.device("cuda")
print(torch.__version__, torch.cuda.get_device_name(0))
AC = AudioConfig(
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
SIZES = {"species": 15039, "audioset": 527, "calltype": 14, "lifestage": 3}
N_SRC = 1_544_753


def make_batch(bs: int, secs: int) -> dict:
    g = torch.Generator().manual_seed(0)
    return {
        "raw_wav": (torch.randn(bs, secs * 32000, generator=g) * 0.1).to(dev),
        "mh_species": torch.randint(0, SIZES["species"], (bs,), generator=g).to(dev),
        "mh_lifestage": torch.randint(-1, 3, (bs,), generator=g).to(dev),
        "mh_source": torch.randint(0, N_SRC, (bs,), generator=g).to(dev),
        "mh_audioset": torch.zeros(bs, 527, device=dev),
        "mh_calltype": torch.zeros(bs, 14, device=dev),
    }


def sync_time(fn, n: int = 8, warm: int = 3) -> float:  # noqa: ANN001
    ts = []
    for i in range(n + warm):
        torch.cuda.synchronize()
        t = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        if i >= warm:
            ts.append(time.perf_counter() - t)
    return float(np.median(ts)) * 1e3


def build(fused: bool = False):  # noqa: ANN201
    model = Model(
        pretrained=False,
        device="cuda",
        audio_config=AC,
        efficientnet_variant="b3",
        head_sizes=SIZES,
        num_sources=N_SRC,
        dropout=0.49,
    )
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=1e-4, fused=fused)
    strategy = MultiHeadStrategy(None, dev, MultiHeadSettings())
    return model, opt, strategy


def full_step(model, opt, strategy, batch) -> None:  # noqa: ANN001
    with torch.autocast("cuda", dtype=torch.bfloat16):
        res = strategy.forward(model, batch)
    opt.zero_grad(set_to_none=True)
    res.loss.backward()
    opt.step()


# ------------------------------------------------------------------ part-by-part
model, opt, strategy = build()
batch = make_batch(256, 5)
wav = batch["raw_wav"]
print("\n== parts of a step (5 s x 256, ms; forward-only unless noted)")
with torch.autocast("cuda", dtype=torch.bfloat16):
    print(f"front-end (log-mel)            {sync_time(lambda: model.process_audio(wav)):7.1f}")
    spec = model.process_audio(wav).contiguous(memory_format=torch.channels_last)
    with torch.no_grad():
        print(f"backbone forward (no grad)     {sync_time(lambda: model.model.features(spec)):7.1f}")
        feats = model.model.features(spec)
        emb = feats.mean(dim=(2, 3))
        print(f"prototype head forward         {sync_time(lambda: model.prototype_logits(feats)):7.1f}")
        print(f"source head forward            {sync_time(lambda: model.source_out(model.source_proj(emb))):7.1f}")
        print(f"species head forward           {sync_time(lambda: model.heads['species'](emb)):7.1f}")


def bwd(loss_fn) -> None:  # noqa: ANN001
    opt.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = loss_fn()
    loss.backward()


tgt = batch["mh_species"]
src = batch["mh_source"]
featd = feats.detach().float()
embd = emb.detach().float()
print(
    f"backbone fwd+bwd               {sync_time(lambda: bwd(lambda: model.model.features(spec).float().mean())):7.1f}"
)
print(
    f"prototype head fwd+bwd         {sync_time(lambda: bwd(lambda: F.cross_entropy(model.prototype_logits(featd).float(), tgt))):7.1f}"
)
print(
    f"source head fwd+bwd            {sync_time(lambda: bwd(lambda: F.cross_entropy(model.source_out(model.source_proj(embd)).float(), src))):7.1f}"
)
print(f"orthogonality loss fwd+bwd     {sync_time(lambda: bwd(model.orthogonality_loss)):7.1f}")


def only_opt() -> None:
    opt.step()


full_step(model, opt, strategy, batch)
print(f"optimizer step alone (Adam)    {sync_time(only_opt):7.1f}")
print(f"FULL STEP                      {sync_time(lambda: full_step(model, opt, strategy, batch)):7.1f}")
del model, opt, strategy
torch.cuda.empty_cache()

# ------------------------------------------------------------------ variants
print("\n== full-step variants (ms/step; 5 s x 256 and 10 s x 128)")
b5, b10 = make_batch(256, 5), make_batch(128, 10)
for cudnn_bench, fused, compiled in itertools.product((False, True), (False, True), (False, True)):
    torch.backends.cudnn.benchmark = cudnn_bench
    model, opt, strategy = build(fused=fused)
    if compiled:
        try:
            model.model.features = torch.compile(model.model.features)
        except Exception as exc:  # noqa: BLE001
            print("compile failed", repr(exc)[:100])
            continue
    try:
        t5 = sync_time(lambda: full_step(model, opt, strategy, b5), n=8, warm=6)
        t10 = sync_time(lambda: full_step(model, opt, strategy, b10), n=8, warm=6)
        print(
            f"cudnn.benchmark={cudnn_bench!s:5} fused_adam={fused!s:5} compile_backbone={compiled!s:5}: "
            f"{t5:6.1f} / {t10:6.1f} ms  -> {2000 / (t5 + t10):.2f} steps/s",
            flush=True,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"variant cudnn={cudnn_bench} fused={fused} compile={compiled} failed: {exc!r}"[:200], flush=True)
    del model, opt, strategy
    torch.cuda.empty_cache()
