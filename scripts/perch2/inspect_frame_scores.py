"""List and inspect the BirdCODE frame-score files (unthresholded detector output)."""

from alp_data.io import filesystem_from_path

ROOT = "gs://sound-event-detection/large_scale_inference/final_apn_clip_pseudo_ensA_040"
fs = filesystem_from_path(ROOT)
for ds in ("xeno-canto", "inaturalist"):
    base = f"{ROOT}/{ds}"
    print("==", base)
    for entry in sorted(fs.ls(base))[:20]:
        print("  ", entry)
    fb = f"{base}/frame_based_predictions"
    try:
        files = sorted(fs.ls(fb))
        sizes = [fs.info(f).get("size", 0) for f in files[:5]]
        print(
            f"   frame_based_predictions: {len(files)} entries; first: {files[:5]}; sizes of first 5 (bytes): {sizes}"
        )
        first = next(
            (f for f in files if f.endswith((".npz", ".npy", ".parquet", ".h5", ".pt", ".pkl", ".yaml", ".json"))), None
        )
        if first:
            print("   inspecting", first)
            with fs.open(first, "rb") as fh:
                data = fh.read() if fs.info(first).get("size", 0) < 400e6 else None
            if data is None:
                print("   too large to load here")
            elif first.endswith(".npz"):
                import io

                import numpy as np

                z = np.load(io.BytesIO(data), allow_pickle=True)
                print("   keys:", z.files[:12], "n keys:", len(z.files))
                for k in z.files[:6]:
                    a = z[k]
                    print("     ", k, a.dtype, a.shape, repr(a.flat[:3] if a.size else a)[:200])
            else:
                print("   head bytes:", data[:400])
        cfgs = [f for f in fs.ls(fb) if f.endswith((".yaml", ".yml", ".json", ".txt"))]
        for c in cfgs[:2]:
            with fs.open(c, "r") as fh:
                print("   ---", c, "\n", fh.read()[:1500])
    except Exception as exc:  # noqa: BLE001
        print("   frame_based_predictions not readable:", repr(exc)[:200])
print("done")
