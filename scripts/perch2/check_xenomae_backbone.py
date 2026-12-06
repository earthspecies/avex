# ruff: noqa: E501
"""Check avex/models/xenomae_vit.py against the published XenoMAE code (bioacoustic-ssl hf_model) on real audio.

Runs in the bioacoustic-ssl venv (jobs/perch2/xenomae_env.sh). avex/models/xenomae_vit.py is imported by file
path (it needs only torch / torchaudio), the reference is XenoMAEModel + XenoMAEFeatureExtractor loaded from the
exported base artifact. CPU float32: front-end and encoder outputs must be bit-identical. With a GPU it also
times forward+backward of the encoder at batch 256 (bf16 autocast), with and without gradient checkpointing.
Usage: python check_xenomae_backbone.py <base artifact dir>
"""

import importlib.util
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

ART = Path(sys.argv[1])
sys.path.insert(0, os.path.expanduser("~/xenomae_src/bioacoustic-ssl"))
from hf_model import XenoMAEFeatureExtractor, XenoMAEModel  # noqa: E402

spec_ = importlib.util.spec_from_file_location("xenomae_vit", os.path.expanduser("~/avex/avex/models/xenomae_vit.py"))
xv = importlib.util.module_from_spec(spec_)
spec_.loader.exec_module(xv)

ref = XenoMAEModel.from_pretrained(ART).eval()
fe = XenoMAEFeatureExtractor.from_pretrained(ART)
state = load_file(ART / "model.safetensors")
print("artifact keys:", len(state), "| pos_embed in artifact:", "pos_embed" in state)
enc = xv.XenoMAEEncoder().eval()
print("load:", enc.load_state_dict({k.removeprefix("encoder."): v for k, v in state.items()}, strict=False))
front = xv.XenoMAEFrontend()

win = np.load(os.path.expanduser("~/esp-data-dev/perch2/eval_cache/pow_test5s_32000_160000.npy"), mmap_mode="r")
wav = torch.from_numpy(np.ascontiguousarray(win[200:206]).astype(np.float32) / 32767.0)
wav[5] = 0.0  # a silent clip too
with torch.no_grad():
    s_ref = fe(wav, sampling_rate=32000, return_tensors="pt")["input_values"]
    s_me = front(wav)
    print("front-end bit-exact:", torch.equal(s_ref, s_me), "max diff", float((s_ref - s_me).abs().max()), tuple(s_me.shape))
    o_ref = ref(s_ref).last_hidden_state
    o_me, _ = enc(s_ref)
    print("encoder bit-exact:", torch.equal(o_ref, o_me), "max diff", float((o_ref - o_me).abs().max()), tuple(o_me.shape))
    # 10 s input through the chunking used by the multi-head model: chunk 2 must equal the second 5 s alone
    s2 = front(torch.cat([wav[:2], wav[2:4]], dim=1).reshape(4, -1))
    print("chunked front-end consistent:", torch.equal(s2, s_me[[0, 2, 1, 3]]),
          "max diff", float((s2 - s_me[[0, 2, 1, 3]]).abs().max()), "(batched FFT of 4 vs 6 clips)")

    # joint 10 s encoding: the pretrained position buffer must equal the sincos table the joint path extends
    print("pos_embed buffer == sincos table:", torch.equal(enc.pos_embed[0], xv.sincos_pos_embed(768, *xv.GRID)),
          "max diff", float((enc.pos_embed[0] - xv.sincos_pos_embed(768, *xv.GRID)).abs().max()))
    jp = enc._joint_pos(2, torch.device("cpu"), torch.float32)
    print("joint pos chunk 0 == pretrained:", torch.equal(jp[:256], enc.pos_embed[0, 1:]))
    tj, _ = enc(s_me[:4], joint_chunks=2)
    print("joint encode shape", tuple(tj.shape), "finite", bool(torch.isfinite(tj).all()))

if torch.cuda.is_available() and os.environ.get("TIME_GPU", "0") == "1":
    dev = torch.device("cuda")
    enc = enc.to(dev).train()
    front = front.to(dev)
    x = torch.randn(256, 160000, device=dev) * 0.1
    for gc in (False, True):
        enc.grad_ckpt = gc
        torch.cuda.reset_peak_memory_stats()
        for i in range(8):
            if i == 3:
                torch.cuda.synchronize()
                t0 = time.time()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                with torch.autocast("cuda", enabled=False):
                    s = front(x)
                tok, _ = enc(s)
                loss = tok[:, 1:].float().mean()
            loss.backward()
        torch.cuda.synchronize()
        print(f"GPU {torch.cuda.get_device_name(0)} batch 256 fwd+bwd grad_ckpt={gc}: {(time.time() - t0) / 5 * 1000:.0f} ms/step, "
              f"peak mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
print("CHECK DONE")
