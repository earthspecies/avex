# ruff: noqa: E501
"""Stage 1 (bearded capuchin): unpack the Dryad version download, extract the RARs, list everything."""

from __future__ import annotations

import collections
import csv
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rar_extract import extract_rar  # noqa: E402

RAW = Path(sys.argv[1])
zf = zipfile.ZipFile(RAW / "dryad_155085.zip")
print("CPROBE outer:", [(i.filename, i.file_size) for i in zf.infolist()])
dl = RAW / "dl"
dl.mkdir(exist_ok=True)
for i in zf.infolist():
    if not i.is_dir():
        (dl / Path(i.filename).name).write_bytes(zf.read(i))
for p in sorted(dl.iterdir()):
    if p.suffix.lower() in (".md", ".txt"):
        print(f"CPROBE ---- {p.name}\n{p.read_text(errors='replace')[:4000]}")

import soundfile as sf  # noqa: E402

for rar in sorted(dl.glob("*.rar")):
    dest = RAW / "extracted" / rar.stem
    backend = extract_rar(rar, dest)
    files = sorted(p for p in dest.rglob("*") if p.is_file())
    print(
        f"CPROBE {rar.name}: backend={backend}; {len(files)} files; ext {dict(collections.Counter(p.suffix.lower() for p in files))}"
    )
    fm = collections.Counter()
    with open(RAW / f"{rar.stem}.files.tsv", "w") as out:
        for p in files:
            rel = p.relative_to(dest)
            try:
                inf = sf.info(str(p))
                rec = (inf.samplerate, inf.channels, inf.subtype, inf.frames)
            except Exception as e:  # noqa: BLE001
                rec = ("ERR", repr(e)[:80], "", 0)
            fm[rec[:3]] += 1
            out.write(f"{rel}\t" + "\t".join(map(str, rec)) + "\n")
    print(f"CPROBE {rar.name} formats: {dict(fm)}")
    dirs = collections.Counter(str(p.relative_to(dest).parent) for p in files)
    print(f"CPROBE {rar.name} dirs: {dict(dirs)}")

import openpyxl  # noqa: E402

for x in sorted(dl.glob("*.xls*")):
    wb = openpyxl.load_workbook(x, read_only=True, data_only=True)
    for ws in wb.worksheets:
        rows = [list(r) for r in ws.iter_rows(values_only=True)]
        out = RAW / f"{x.stem}.{ws.title.replace(' ', '_')}.csv"
        with open(out, "w", newline="") as f:
            csv.writer(f).writerows(rows)
        print(
            f"CPROBE xlsx {x.name} sheet {ws.title!r}: {len(rows)} rows x {max(map(len, rows), default=0)} cols -> {out.name}"
        )
        for r in rows[:4]:
            print("   ", r[:8])
print("CPROBE_DONE")
