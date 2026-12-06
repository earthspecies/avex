"""Load the a2o_soundscapes alp-data dataset (both splits) and decode a few items."""

import time

import numpy as np
from alp_data.dataset import DatasetConfig, dataset_from_config

for split in ("test", "test_5s"):
    t0 = time.time()
    ds, _ = dataset_from_config(DatasetConfig(dataset_name="a2o_soundscapes", split=split, sample_rate=32000))
    print(split, "rows:", len(ds), ds.columns[:6])
    for i in (0, len(ds) // 2, len(ds) - 1):
        it = ds[i]
        a = np.asarray(it["audio"])
        extra = it["ebird_code_multilabel"] if split == "test_5s" else f"{len(it['selection_table'])} boxes"
        print(f"  [{i}] {it['32khz_path'][:60]} sr={it['sample_rate']} dur={len(a) / it['sample_rate']:.2f}s rms={float(np.sqrt((a**2).mean())):.4f} {extra}")
    print(split, f"ok ({time.time() - t0:.1f}s)")
ds, _ = dataset_from_config(DatasetConfig(dataset_name="a2o_soundscapes", split="test_5s", sample_rate=16000))
it = ds[5]
print("16k resample path:", it["sample_rate"], len(it["audio"]), it["audio_fp"][:50])
print("labels:", len(ds.get_available_labels()), ds.get_available_labels("eBird Code")[:5])
print("CHECK_A2O_OK")
