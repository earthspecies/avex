"""Print the structure of the Dryad plains-zebra download (nested zips included)."""

from __future__ import annotations

import collections
import io
import sys
import zipfile
from pathlib import Path

RAW = Path(sys.argv[1])
for z in sorted(RAW.glob("dryad_*.zip")):
    zf = zipfile.ZipFile(z)
    print(f"ZLIST {z.name}: {[(i.filename, i.file_size) for i in zf.infolist()]}")
    for i in zf.infolist():
        if i.filename.lower().endswith(".zip"):
            inner = zipfile.ZipFile(io.BytesIO(zf.read(i)))
            infos = [x for x in inner.infolist() if not x.is_dir()]
            dirs = collections.Counter()
            exts = collections.Counter()
            ex = {}
            for x in infos:
                d = x.filename.rsplit("/", 1)[0] if "/" in x.filename else "."
                dirs[d] += 1
                exts[x.filename.rsplit(".", 1)[-1].lower()] += 1
                ex.setdefault(d, []).append(x.filename.rsplit("/", 1)[-1])
            print(f"ZLIST inner {i.filename}: {len(infos)} files, ext {dict(exts)}")
            for d, n in sorted(dirs.items()):
                print(f"ZLIST   dir {d}: {n} files; e.g. {ex[d][:6]}")
            for x in infos:
                if x.filename.lower().endswith((".csv", ".txt", ".md", ".xlsx", ".r", ".py", ".ipynb", ".rmd")):
                    print(f"ZLIST   doc {x.filename} {x.file_size}")
                    if x.filename.lower().endswith((".csv", ".txt", ".md")) and "__MACOSX" not in x.filename:
                        print(inner.read(x)[:1500].decode("utf8", "replace"))
        elif i.filename.lower().endswith((".md", ".txt")):
            print(zf.read(i).decode("utf8", "replace"))
print("ZLIST_DONE")

# Second pass: save the small metadata tables and a per-file audio header listing for inspection.
import soundfile as sf  # noqa: E402

META = RAW / "dryad_meta"
META.mkdir(exist_ok=True)
zf = zipfile.ZipFile(sorted(RAW.glob("dryad_*.zip"))[0])
for i in zf.infolist():
    if not i.filename.lower().endswith(".zip"):
        (META / i.filename).write_bytes(zf.read(i))
        continue
    inner = zipfile.ZipFile(io.BytesIO(zf.read(i)))
    with open(META / (i.filename + ".audio_headers.tsv"), "w") as out:
        for x in inner.infolist():
            low = x.filename.lower()
            base = x.filename.rsplit("/", 1)[-1]
            if low.endswith(".csv") and "checkpoint" not in low:
                (META / base).write_bytes(inner.read(x))
            elif low.endswith(".wav"):
                info = sf.info(io.BytesIO(inner.read(x)))
                out.write(f"{x.filename}\t{info.samplerate}\t{info.channels}\t{info.subtype}\t{info.frames}\n")
print("ZLIST2_DONE", sorted(p.name for p in META.iterdir()))
