"""Check that CheckpointManager writes straight to a gs:// output_dir and that nothing lands on NFS.

Saves a small model + optimizer through the real save path, reads it back through the resume path,
and reports where cloudpathlib / the ESP cache put local copies.
Usage: python scripts/perch2/check_gcs_checkpointing.py gs://bucket/prefix
"""

import os
import sys
import time

import torch
from alp_data.io import anypath, filesystem_from_path

from avex.training.checkpoint_manager import CheckpointManager

dest = sys.argv[1].rstrip("/") + f"/_ckpt_test_{int(time.time())}"
print("anypath type:", type(anypath(dest)).__mro__)
model = torch.nn.Linear(2048, 4096)  # ~33 MB, so a real multi-part upload happens
opt = torch.optim.Adam(model.parameters())
model(torch.randn(4, 2048)).sum().backward()
opt.step()
mgr = CheckpointManager(model_dir=dest, checkpoint_freq=1)
t = time.time()
mgr.save_checkpoint(model, opt, None, None, epoch=1, best_val_acc=0.5)
mgr.save_checkpoint(model, opt, None, None, epoch=1, best_val_acc=0.5, is_best=True)
print(f"saved in {time.time() - t:.1f}s")
fs = filesystem_from_path(anypath(dest))
print("listing:", sorted((e["name"].rsplit("/", 1)[-1], e["size"]) for e in fs.ls(dest, detail=True)))
m2 = torch.nn.Linear(2048, 4096)
o2 = torch.optim.Adam(m2.parameters())
state = mgr.load_checkpoint(dest + "/checkpoint_epoch_001.pt", m2, o2, None, None)
print("resume state:", state, "weights equal:", torch.equal(m2.weight, model.weight))
for env in ("CLOUDPATHLIB_LOCAL_CACHE_DIR", "ESP_CACHE_HOME"):
    d = os.environ.get(env)
    if d and os.path.isdir(d):
        files = [(r, f) for r, _, fs in os.walk(d) for f in fs]
        print(f"{env}={d}: {len(files)} files left", files[:5])
home_cache = os.path.expanduser("~/.cache/esp")
print("~/.cache/esp has test files:", [f for r, _, fs in os.walk(home_cache) for f in fs if "_ckpt_test" in r] if os.path.isdir(home_cache) else "no dir")
fs.rm(dest, recursive=True)
print("GCSCKPT OK")
