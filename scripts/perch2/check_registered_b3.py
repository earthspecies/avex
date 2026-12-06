"""Check the registered B3 encoders: load_model(name, return_features_only=True) must reproduce the saved
mean-pooled embeddings of the multi-head model (cosine ~1) on cached evaluation windows. CPU job."""

import sys

import numpy as np
import torch

from avex import load_model

sys.path.insert(0, "scripts/perch2")
import embed_space_compare as E  # noqa: E402

win, _ = E.load_set("giant_otters")
wav = torch.from_numpy(np.ascontiguousarray(win[:64])).float().div_(32767.0)
for name, ref in (("perch2_recreation_effnetb3_kd", "b3_distilled"), ("perch2_recreation_effnetb3_kd_mean", "b3kd_mean_final")):
    m = load_model(name, return_features_only=True, device="cpu").eval()
    with torch.no_grad():
        f = m(wav)
        short = m(wav[:2, :8000])  # 0.25 s clip
    e = torch.nn.functional.normalize(f.flatten(2).mean(2), dim=1).numpy()
    r = E.norm(np.load(E.OUT / f"emb_{ref}_giant_otters.npy")[:64].astype(np.float32))
    print("CHECK", name, "feature map", tuple(f.shape), "short clip", tuple(short.shape), "cosine to saved embedding: mean %.4f min %.4f" % ((e * r).sum(1).mean(), (e * r).sum(1).min()), flush=True)
print("DONE")
