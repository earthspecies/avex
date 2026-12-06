"""Resample the A2O (Doohan et al., Zenodo 23108062) soundscapes to 32 kHz mono FLAC, one file at a time.

Usage: python resample_a2o.py <extracted_root> <out_root>
Writes <out_root>/<site_dir>/<stem>.flac and <out_root>/../audio_index.csv (file, sr_in, n_in, dur_in, n_out, dur_out).
"""

import csv
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
rows = []
for f in sorted(src.rglob("*.flac")):
    audio, sr = sf.read(f, dtype="float32", always_2d=True)
    mono = audio.mean(1)
    out = soxr.resample(mono, sr, 32000, quality="VHQ").astype(np.float32)
    rel = f.relative_to(src)
    o = dst / rel
    o.parent.mkdir(parents=True, exist_ok=True)
    sf.write(o, np.clip(out, -1, 1), 32000, format="FLAC", subtype="PCM_16")
    rows.append([str(rel), sr, audio.shape[1], len(mono), len(mono) / sr, len(out), len(out) / 32000])
    print(rel, sr, audio.shape, f"{len(mono) / sr:.2f}s -> {len(out) / 32000:.2f}s", flush=True)
with open(dst.parent / "audio_index.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["file", "sr_in", "channels_in", "n_in", "dur_in", "n_out", "dur_out"])
    w.writerows(rows)
print("RESAMPLED", len(rows), "files; total hours", sum(r[4] for r in rows) / 3600)
