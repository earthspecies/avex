"""Stage 1: fetch the needed members of the Edmond zip with range requests and print structure."""

from __future__ import annotations

import collections
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rtree  # noqa: E402
from remote_zip import open_remote_zip  # noqa: E402

URL = "https://edmond.mpg.de/api/access/datafile/223794"
RAW = Path(sys.argv[1])
RAW.mkdir(parents=True, exist_ok=True)

zf, rf = open_remote_zip(URL)
infos = zf.infolist()
print(f"PROBE zip size {rf.size} entries {len(infos)} requests {rf.n_requests} bytes {rf.n_bytes}", flush=True)
with open(RAW / "zip_listing.tsv", "w") as f:
    for i in infos:
        f.write(f"{i.filename}\t{i.file_size}\t{i.compress_size}\n")
tot = collections.Counter()
cnt = collections.Counter()
for i in infos:
    k = "/".join(i.filename.split("/")[:4])
    tot[k] += i.file_size
    cnt[k] += 1
for k, v in sorted(tot.items(), key=lambda kv: -kv[1])[:40]:
    print(f"PROBE dir {k}\t{cnt[k]} files\t{v / 1e6:.1f} MB")
for i in infos:
    n = i.filename.lower()
    if n.endswith((".rdata", ".xlsx", ".rds")) or "call type" in n or "readme" in n:
        print(f"PROBE file {i.filename}\t{i.file_size}")

WANT = [
    "voice_paper/ANALYSIS/RESULTS/00_run_methods/all_data.RData",
    "voice_paper/ANALYSIS/RESULTS/00_run_methods/waves.RData",
]
WANT += [
    i.filename
    for i in infos
    if i.filename.endswith(("context - 2020.xlsx", "annotations - 2021.xlsx", "annotations - 2020.csv"))
]
names = {i.filename: i for i in infos}
for w in WANT:
    if w not in names:
        print(f"PROBE MISSING {w}")
        continue
    out = RAW / w.replace("/", "__").replace(" ", "_")
    if not (out.exists() and out.stat().st_size == names[w].file_size):
        with zf.open(w) as src, open(out, "wb") as dst:
            while True:
                b = src.read(4 << 20)
                if not b:
                    break
                dst.write(b)
    print(
        f"PROBE extracted {out} {out.stat().st_size} (requests {rf.n_requests}, {rf.n_bytes / 1e6:.0f} MB fetched)",
        flush=True,
    )

import pandas as pd  # noqa: E402
import rdata  # noqa: E402

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 60)
pd.set_option("display.max_rows", 400)
for w in WANT[:2]:
    p = RAW / w.replace("/", "__").replace(" ", "_")
    parsed = rdata.parser.parse_file(p)
    print(f"PROBE parsed {p.name}: top {rtree.tname(parsed.object)}", flush=True)
    for name, obj in rtree.pairlist(parsed.object):
        print(f"PROBE var {name}: {rtree.describe(obj)}", flush=True)
        if "data.frame" in rtree.rclass(obj):
            df = rtree.dataframe(obj)
            print(df.head(5).to_string())
            for c in df.columns:
                nun = df[c].nunique(dropna=False)
                print(f"PROBE   col {c}: nunique={nun} na={df[c].isna().sum()}")
                if nun <= 400 and c not in ("fs",):
                    print(df[c].value_counts(dropna=False).to_string())
    del parsed
print("PROBE_DONE")
