"""Decode a random sample of the uploaded 32 kHz FLACs (downloaded copies) and compare durations with the index.

Usage: python verify_a2o.py <audio_index.csv> <dir with downloaded sample files (same relative paths)>
"""

import csv
import sys
from pathlib import Path

import soundfile as sf

idx = {r["file"]: r for r in csv.DictReader(open(sys.argv[1]))}
root = Path(sys.argv[2])
bad = 0
for f in sorted(root.rglob("*.flac")):
    rel = str(f.relative_to(root))
    a, sr = sf.read(f, dtype="float32", always_2d=True)
    exp = float(idx[rel]["dur_in"])
    ok = sr == 32000 and a.shape[1] == 1 and abs(a.shape[0] / sr - exp) < 0.01
    bad += not ok
    print("VERIFY", "OK " if ok else "BAD", rel, sr, a.shape, f"{a.shape[0] / sr:.3f}s vs source {exp:.3f}s", f"rms={float((a**2).mean() ** 0.5):.4f}")
print("VERIFY_DONE bad =", bad)
