"""Write backbone-only ("features.*") state dicts of the multi-head B3 runs, upload them to GCS, and check that
load_model(name, checkpoint_path=<slim>, return_features_only=True) reproduces the saved embeddings. CPU job."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from avex import load_model

sys.path.insert(0, "scripts/perch2")
import embed_space_compare as E  # noqa: E402

G = "gs://foundation-models/perch2-recreation"
RUNS = {
    "b3kd": ("multihead_recipe_b3kd/2026-11-29_06-26-48", "perch2_recreation_effnetb3_kd", "b3_distilled"),
    "b3kd_mean": ("multihead_recipe_b3kd_mean/2026-12-05_04-58-21", "perch2_recreation_effnetb3_kd_mean", "b3kd_mean_final"),
}
tmp = Path(f"/scratch/{os.environ['USER']}/embed_compare_{os.environ.get('SLURM_JOB_ID', 'local')}")
tmp.mkdir(parents=True, exist_ok=True)
win, _ = E.load_set("giant_otters")
wav = torch.from_numpy(np.ascontiguousarray(win[:64])).float().div_(32767.0)
for tag, (run, name, ref) in RUNS.items():
    full = tmp / f"{tag}_full.pt"
    subprocess.run(["gsutil", "-q", "cp", f"{G}/{run}/final_model.pt", str(full)], check=True)
    state = torch.load(full, map_location="cpu", weights_only=False)
    state = state.get("model_state_dict", state)
    state = {k.removeprefix("module.").replace("_orig_mod.", ""): v for k, v in state.items()}
    slim = {k.removeprefix("model."): v for k, v in state.items() if k.startswith("model.features.")}
    full.unlink()
    local = Path.home() / f"esp-data-dev/models/perch2_multihead_recipe_{tag}/final_model_features.pt"
    if local.exists():
        old = torch.load(local, map_location="cpu", weights_only=False)
        same = set(old) == set(slim) and all(torch.equal(old[k], slim[k]) for k in slim)
        print("SLIM", tag, "existing local file identical to this backbone:", same, flush=True)
    else:
        local.parent.mkdir(parents=True, exist_ok=True)
        torch.save(slim, local)
    out = tmp / f"perch2_multihead_recipe_{tag}_features.pt"
    torch.save(slim, out)
    dst = f"{G}/slim/{out.name}"
    subprocess.run(["gsutil", "-q", "cp", str(out), dst], check=True)
    print("SLIM", tag, len(slim), "keys", sum(v.numel() for v in slim.values() if v.is_floating_point()) / 1e6, "M params,", out.stat().st_size >> 20, "MB ->", dst, flush=True)
    m = load_model(name, checkpoint_path=dst, return_features_only=True, device="cpu").eval()
    with torch.no_grad():
        e = torch.nn.functional.normalize(m(wav).flatten(2).mean(2), dim=1).numpy()
    r = E.norm(np.load(E.OUT / f"emb_{ref}_giant_otters.npy")[:64].astype(np.float32))
    print("CHECK", name, "from slim file: cosine to saved embedding mean %.4f min %.4f" % ((e * r).sum(1).mean(), (e * r).sum(1).min()), flush=True)
print("DONE")
