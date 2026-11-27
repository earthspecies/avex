# ruff: noqa: E501
"""Monk parakeet call-type validation set from the Edmond deposit doi:10.17617/3.RUIM5I.

Inputs (extracted from main_repository.zip with range requests by probe.py):
  all_data.RData  -> data frame `st` (one row per call) and `data_sets` (authors' class -> fs)
  waves.RData     -> named list of tuneR Wave objects (44.1 kHz, 16 bit), names = fs
Usage: build_monk_parakeet.py <raw_dir> <out_dir>
"""

from __future__ import annotations

import collections
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rtree  # noqa: E402
from common import count_table, duration_summary, to_mono_32k, write_manifest, write_wav16  # noqa: E402

# Python copy of `types_include` in "ANALYSIS/CODE/01 audio analysis/call type classification.R"
# (github.com/simeonqs/The_effect_of_social_structure_on_vocal_flexibility_in_monk_parakeets,
# Zenodo doi:10.5281/zenodo.13906800). Entries commented out in the R file are left out, i.e.
# those raw labels are unmapped and dropped (contact-like, short alarm, tut, krk, mixes ...).
TYPES_INCLUDE = {
    "contact": ["contact", "contact (ladder start)", "contact (mix alarm)", "contact (high freq)", "contat"],
    "short_contact": [
        "short contact",
        "tjup (short contact)",
        "short contact (ladder)",
        "t short contact",
        "short contact (flat)",
    ],
    "growl": [
        "growl (upsweep)",
        "growl (kraa)",
        "growl (kree)",
        "growl (wow)",
        "growl (downsweep)",
        "growl (kraa - wow)",
        "growl (kraa - rise)",
        "growl (agitaged)",
        "growl (agitated)",
        "growl (rise)",
        "growl or alarm",
        "growl (flight)",
    ],
    "growl_low": ["growl", "grow"],
    "trruup": ["trruup", "trruup (trruupt)"],
    "tjup": ["tjep", "tjup", "tjup (ladder)", "tjup (pip)"],
    "tja": ["tja", "tjagrrt", "tja (tjiep)", "tjarp", "trjap", "trjarp", "tje"],
    "alarm": ["alarm", "alarm (downsweep)", "alarm (viwi)", "alarn", "alarm (rise)", "alarn", "alarm (weird)"],
    "other_tonal": [
        "dash",
        "dash (long)",
        "dash (up)",
        "dash (long high)",
        "tjup (dash)",
        "tonal (long)",
        "tonal (short)",
        "tonal split",
    ],
    "kaw": ["kaw", "kew", "short kaw", "flat kaw"],
    "frill": [
        "friep",
        "friwiep",
        "piep",
        "prjup",
        "prrfiew",
        "krwiep",
        "prriew",
        "tuwiep",
        "fjiep",
        "fliep",
        "tufriep",
        "fiep",
    ],
}
RAW2CLASS: dict[str, str] = {}
for _cls, _raws in TYPES_INCLUDE.items():
    for _r in _raws:
        assert RAW2CLASS.get(_r, _cls) == _cls, _r
        RAW2CLASS[_r] = _cls

RAW, OUT = Path(sys.argv[1]), Path(sys.argv[2])
P = "voice_paper__ANALYSIS__RESULTS__00_run_methods__"
import rdata  # noqa: E402

top = dict(rtree.pairlist(rdata.parser.parse_file(RAW / f"{P}all_data.RData").object))
st = rtree.dataframe(top["st"])
ds_names = rtree.strvec(rtree.attrs(top["data_sets"])["names"])
authors = {n: set(rtree.strvec(v)) for n, v in zip(ds_names, top["data_sets"].value, strict=True)}
del top
print(f"MONK st rows {len(st)}; authors' data_sets sizes: " + ", ".join(f"{k}={len(v)}" for k, v in authors.items()))

st["cls"] = pd.Series([RAW2CLASS.get(v) if isinstance(v, str) else None for v in st["call type"]], dtype=object)
st["year"] = st["file"].str[:4]
unc = st["uncertain"].fillna(0).astype(float) == 1
# cross-check the python mapping against the class membership stored by the authors
fs2auth = collections.defaultdict(list)
for k, v in authors.items():
    if k != "loud_contact":
        for fs in v:
            fs2auth[fs].append(k)
n_agree = n_only_py = n_only_auth = 0
multi = collections.Counter()
for fs, c, raw in zip(st["fs"], st["cls"], st["call type"], strict=True):
    c = c if isinstance(c, str) else None
    a = fs2auth.get(fs, [])
    if c is not None and a == [c]:
        n_agree += 1
    elif c is not None and a:
        multi[(raw, c, "+".join(a))] += 1
    elif c is not None:
        n_only_py += 1
    elif a:
        n_only_auth += 1
xcheck = (
    f"of all {len(st)} rows, {n_agree} get the same single class; {n_only_py} are mapped here but in none of the "
    f"authors' sets; {n_only_auth} are in an authors' set but unmapped here; differing or multiple membership "
    f"(raw label, class here, authors' sets): {dict(multi) if multi else 'none'}"
)
print("MONK cross-check: " + xcheck)

drop_unc = st[unc]
drop_na = st[~unc & st["call type"].isna()]
drop_unmapped = st[~unc & st["call type"].notna() & st["cls"].isna()]
keep = st[~unc & st["cls"].notna()].copy()
unm_counts = drop_unmapped["call type"].value_counts()
print(
    f"MONK keep {len(keep)}; dropped uncertain {len(drop_unc)}, call type NA {len(drop_na)}, unmapped {len(drop_unmapped)}"
)
print("MONK unmapped raw labels: " + "; ".join(f"{k} ({v})" for k, v in unm_counts.items()))

waves_obj = dict(rtree.pairlist(rdata.parser.parse_file(RAW / f"{P}waves.RData").object))["waves"]
wnames = rtree.strvec(rtree.attrs(waves_obj)["names"])
waves = dict(zip(wnames, waves_obj.value, strict=True))
print(f"MONK waves {len(waves)}", flush=True)

if OUT.exists():
    shutil.rmtree(OUT)
(OUT / "audio").mkdir(parents=True)
rows, extra = [], []
stats = collections.Counter()
srs = collections.Counter()
for r in keep.itertuples(index=False):
    fs = r.fs
    w = waves.get(fs)
    if w is None:
        stats["no_wave"] += 1
        continue
    a = rtree.attrs(w)
    sr = int(np.asarray(a["samp.rate"].value)[0])
    bit = int(np.asarray(a["bit"].value)[0])
    stereo = bool(np.asarray(a["stereo"].value)[0])
    left = np.asarray(a["left"].value, dtype=np.int64)
    right = np.asarray(a["right"].value, dtype=np.int64) if stereo else np.zeros(0, dtype=np.int64)
    srs[(sr, bit, stereo)] += 1
    ch = int(r.Channel) if r.Channel == r.Channel else 1
    x = left  # the authors analyse @left (their loader already swapped in the right channel if left clipped)
    if stereo and len(right) == len(left):
        stats["stereo"] += 1
        stats["stereo_identical_channels"] += int(np.array_equal(left, right))
    if len(x) == 0:
        stats["empty_wave"] += 1
        continue
    full = float(2 ** (bit - 1))
    n_sat = int(np.sum(np.abs(x) >= full - 1))
    y = to_mono_32k(x / full, sr)
    n_over = write_wav16(OUT / "audio" / f"{fs}.wav", y)
    dur = len(y) / 32000
    rows.append(
        {
            "clip_id": fs,
            "path": f"audio/{fs}.wav",
            "call_type": r.cls,
            "individual": r.bird,
            "group": r.bird,
            "duration_s": f"{dur:.4f}",
            "orig_sr": sr,
            "source_file": f"{r.file}.wav",
        }
    )
    extra.append(
        {
            "clip_id": fs,
            "call_type_raw": "",
            "year": r.year,
            "context": r.context,
            "raven_channel": ch,
            "begin_s": "",
            "end_s": "",
            "source_saturated_samples": n_sat,
            "peak_dbfs": f"{20 * np.log10(max(np.abs(x).max(), 1) / full):.1f}",
            "resample_clipped_samples": n_over,
        }
    )
    stats["written"] += 1
    stats["source_saturated_clips"] += int(n_sat > 0)
    stats["resample_clipped_clips"] += int(n_over > 0)
# raw call type via plain column access (itertuples renames columns with spaces)
raw_by_fs = dict(zip(keep["fs"], keep["call type"], strict=True))
beg = dict(zip(keep["fs"], keep["Begin.Time..s."], strict=True))
end = dict(zip(keep["fs"], keep["End.Time..s."], strict=True))
for e in extra:
    e["call_type_raw"], e["begin_s"], e["end_s"] = raw_by_fs[e["clip_id"]], beg[e["clip_id"]], end[e["clip_id"]]
write_manifest(OUT / "manifest.csv", rows)
write_manifest(OUT / "manifest_extra.csv", extra, list(extra[0].keys()))

table = count_table(rows)
dsum = duration_summary(rows)
year_ct = collections.Counter((e["year"], r["call_type"]) for e, r in zip(extra, rows, strict=True))
years = collections.Counter(e["year"] for e in extra)
per_bird = collections.Counter(r["individual"] for r in rows)
pb = np.array(sorted(per_bird.values()))
raw_map_counts = collections.Counter((r["call_type"], e["call_type_raw"]) for e, r in zip(extra, rows, strict=True))
print("MONK stats", dict(stats), "formats (sr, bit, stereo):", dict(srs))
print("MONK " + dsum)
print("MONK clips per year:", dict(years))
print("MONK_TABLE\n" + table)

map_lines = []
for cls, raws in TYPES_INCLUDE.items():
    uniq = list(dict.fromkeys(raws))
    map_lines.append(f"- **{cls}** <- " + ", ".join(f"`{x}` ({raw_map_counts.get((cls, x), 0)})" for x in uniq))
readme = f"""# monk_parakeet — call-type (repertoire) validation set

Monk parakeet (*Myiopsitta monachus*) calls of individually marked wild birds, Barcelona, 2020 and 2021 seasons.

- Source deposit: Edmond doi:10.17617/3.RUIM5I, file `main_repository.zip` (id 223794),
  https://edmond.mpg.de/api/access/datafile/223794 — licence **MIT**.
- Papers: Smeele et al. 2023, R. Soc. Open Sci., doi:10.1098/rsos.230835; Smeele et al. 2025, doi:10.1098/rsos.241717.
- Route: the zip was opened remotely with HTTP range requests (about 0.2 GB of 9 GB fetched). Audio comes from
  `voice_paper/ANALYSIS/RESULTS/00_run_methods/waves.RData` (named list of tuneR `Wave` objects, the authors' own
  cuts of each Raven selection), labels from the data frame `st` in `.../00_run_methods/all_data.RData`, both
  parsed with the python `rdata` parser. The `clips_2020` WAV folder was not needed.
- Built by `scripts/perch2/repertoire/build_monk_parakeet.py` (job `jobs/perch2/repertoire_ingest.sh`, STAGE=monk).

## Format
`audio/<clip_id>.wav`: mono, 16-bit PCM, 32 kHz (soxr VHQ from 44.1 kHz), the call only, no padding.
`clip_id` = the authors' `fs` key = `<recording basename>-<Raven selection number>`.
`manifest.csv`: clip_id, path, call_type, individual, group, duration_s, orig_sr, source_file.
`individual` = `group` = the bird ID (`bird` column). `source_file` = original field recording (not included here).
`manifest_extra.csv`: raw call-type label, year, behavioural context, Raven channel, selection begin/end in the
source recording, peak level and saturation counts.

## Label mapping
The free-text `call type` of each row was mapped to 11 classes with an exact-string python copy of `types_include`
in `ANALYSIS/CODE/01 audio analysis/call type classification.R` of the 2025 paper's repository
(github.com/simeonqs/The_effect_of_social_structure_on_vocal_flexibility_in_monk_parakeets, Zenodo
doi:10.5281/zenodo.13906800). Raw labels (number of kept clips in brackets):

{chr(10).join(map_lines)}

Entries that are commented out in the R file (`contact_mix`, `other`, `short alarm`, `tut`, ...) are unmapped.
Cross-check against the class membership the authors stored in `all_data.RData` (`data_sets`): {xcheck}.

## Counts
{len(rows)} clips, {len(per_bird)} birds, {len(set(r["source_file"] for r in rows))} source recordings;
by year: {dict(sorted(years.items()))}.

{table}

Clips per bird: min {pb.min()}, median {int(np.median(pb))}, max {pb.max()}; birds with fewer than 5 clips: {int((pb < 5).sum())}.
{dsum}.

## Dropped
- `uncertain == 1` (caller identity uncertain): {len(drop_unc)} rows.
- `call type` missing: {len(drop_na)} rows.
- raw call type not in the mapping: {len(drop_unmapped)} rows — {"; ".join(f"{k} ({v})" for k, v in unm_counts.items())}.
- no waveform / empty waveform: {stats["no_wave"]} / {stats["empty_wave"]}.

## Caveats
- 8 `tjup (ladder)` clips are `tjup` here (2025 mapping) but are listed under both `tjup` and `other_tonal` in the
  `data_sets` object of the 2023 deposit (see the cross-check above).
- Strong class imbalance: `contact` is the majority class; `frill` and `other_tonal` are small and are
  catch-all groups of several raw labels (see the mapping).
- `growl_low` is the bare label `growl`; `growl` is every qualified growl (kraa, kree, upsweep ...) and also
  `growl or alarm` — this follows the authors' file literally.
- Calls are short: {dsum}. The clip boundaries are the authors' Raven selections; no padding or context is added.
- Source recordings: (sample rate, bit depth, stereo) counts {dict(srs)}. The Wave objects are stereo
  ({stats["stereo"]} clips, {stats["stereo_identical_channels"]} with identical channels); the **left** channel is used,
  as in the authors' analysis (their loader replaced left by right when left was at full scale). The channels were
  not averaged.
- Clips whose source contains full-scale samples: {stats["source_saturated_clips"]}; clips where resampling overshoot
  had to be clipped to 16 bit: {stats["resample_clipped_clips"]} (see `manifest_extra.csv`).
- Many calls come from the same recording/sequence of one bird (`source_file`), so clips of one bird are far from
  independent: always split by `group`.
- Field recordings contain other birds and background noise; overlapping calls were not removed here.
"""
(OUT / "README.md").write_text(readme)
print(f"MONK_DONE {OUT} clips={len(rows)}")
