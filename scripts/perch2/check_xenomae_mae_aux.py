# ruff: noqa: E501
"""Parity of our MAE port (avex/models/xenomae_vit.py: forward_masked + XenoMAEDecoder + mae_loss) with their MAE
(bioacoustic-ssl commit 6c3c6fd, soundscape_ssl.models.architectures.mae.MAE, configs/module/model/mae.yaml) on
real audio: same XC_1M.ckpt weights, same spectrograms, same torch seed for the random mask. CPU float32.
Runs in the bioacoustic-ssl venv. Usage: python check_xenomae_mae_aux.py
"""

import importlib.util
import os
import sys

import numpy as np
import torch
import yaml

OLD = os.path.expanduser("~/xenomae_src/bioacoustic-ssl-6c3c6fd")
sys.path.insert(0, f"{OLD}/src")
from soundscape_ssl.models.architectures.mae import MAE  # noqa: E402

spec_ = importlib.util.spec_from_file_location("xenomae_vit", os.path.expanduser("~/avex/avex/models/xenomae_vit.py"))
xv = importlib.util.module_from_spec(spec_)
spec_.loader.exec_module(xv)

CKPT = os.path.expanduser("~/esp-data-dev/perch2/xenomae/moritz_earthspecies_org/soundscape_mae/checkpoints/XC_1M.ckpt")
ck = torch.load(CKPT, map_location="cpu", weights_only=False)
print("checkpoint keys:", [k for k in ck if k != "model"], "| step:", ck.get("step", ck.get("global_step")))
for k in ("hparams", "config", "cfg", "hyper_parameters"):
    if k in ck:
        print(k, str(ck[k])[:1500])
state = ck["model"]
cfg = yaml.safe_load(open(f"{OLD}/configs/module/model/mae.yaml"))
ref = MAE(**{**cfg, "img_size": tuple(cfg["img_size"])}).eval()
print("their MAE load:", ref.load_state_dict(state, strict=True))

enc = xv.XenoMAEEncoder().eval()
print("our encoder load:", enc.load_state_dict({k[8:]: v for k, v in state.items() if k.startswith("encoder.")}, strict=True))
dec = xv.XenoMAEDecoder().eval()
print("our decoder load:", dec.load_state_dict({k[8:]: v for k, v in state.items() if k.startswith("decoder.")}, strict=True))

win = np.load(os.path.expanduser("~/esp-data-dev/perch2/eval_cache/pow_test5s_32000_160000.npy"), mmap_mode="r")
wav = torch.from_numpy(np.ascontiguousarray(win[300:308]).astype(np.float32) / 32767.0)
spec = xv.XenoMAEFrontend()(wav)
with torch.no_grad():
    for seed in (0, 1):
        torch.manual_seed(seed)
        r = ref(spec)
        torch.manual_seed(seed)
        lat, mask, ids = enc.forward_masked(spec, float(cfg["mask_ratio"]))
        pred = dec(lat, ids)
        loss = xv.mae_loss(spec, pred, mask)
        print(f"seed {seed}: mask equal {torch.equal(mask, r['mask'])} | pred bit-exact {torch.equal(pred, r['pred'])} "
              f"max diff {float((pred - r['pred']).abs().max()):.2e} | loss ours {float(loss):.6f} theirs {float(r['loss']):.6f} "
              f"equal {torch.equal(loss, r['loss'])}")
    # scale reference: loss of an untrained decoder, and at other mask ratios
    torch.manual_seed(0)
    lat, mask, ids = enc.forward_masked(spec, 0.75)
    print("random-init decoder loss:", float(xv.mae_loss(spec, xv.XenoMAEDecoder()(lat, ids), mask)))
    for mr in (0.5, 0.9):
        torch.manual_seed(0)
        lat, mask, ids = enc.forward_masked(spec, mr)
        print(f"pretrained loss at mask_ratio {mr}:", float(xv.mae_loss(spec, dec(lat, ids), mask)))
print("MAE CHECK DONE")
