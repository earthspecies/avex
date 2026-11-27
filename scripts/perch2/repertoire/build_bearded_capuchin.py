# ruff: noqa: E501
"""Bearded capuchin call-type validation set from the Dryad deposit doi:10.5061/dryad.nvx0k6dsn (CC0).

Input (prepared by probe_capuchin.py): <raw_dir>/dl/Acoustic_Measurements.xlsx and the extracted RARs under
<raw_dir>/extracted/{measured_calls,25_calls}/.
Usage: build_bearded_capuchin.py <raw_dir> <out_dir>
"""

from __future__ import annotations

import collections
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import openpyxl
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import count_table, duration_summary, to_mono_32k, write_manifest, write_wav16  # noqa: E402

CALL_MAP = {  # xlsx `call` -> class name
    "Hip": "hip",
    "Contact note": "contact_note",
    "Trill": "trill",
    "Grgr": "grgr",
    "Chihui": "chihui",
    "Food associated WS": "food_associated_whistle_series",
    "Double hip": "double_hip",
    "Aggressive contact note": "aggressive_contact_note",
    "Raspy oestrous call": "raspy_oestrous_call",
    "Sirena": "sirena",
}
RAW, OUT = Path(sys.argv[1]), Path(sys.argv[2])


def key_of(name: str) -> tuple[str, int] | None:
    m = re.match(r"^([A-Za-z]+)_(\d+)_([A-Za-z]+)$", name.strip())
    return (m[1].upper(), int(m[2])) if m else None


def num(v) -> float | None:  # noqa: ANN001
    try:
        return float(str(v).replace(",", "."))
    except (TypeError, ValueError):
        return None


def convert(src: Path, dst: Path) -> dict:
    x, sr = sf.read(str(src), dtype="float64", always_2d=True)
    n_sat = int(np.sum(np.abs(x) >= 32767 / 32768))
    y = to_mono_32k(x.mean(axis=1), sr)
    n_over = write_wav16(dst, y)
    return {
        "sr": sr,
        "channels": x.shape[1],
        "dur": len(y) / 32000,
        "n_sat": n_sat,
        "n_over": n_over,
        "peak": 20 * np.log10(max(float(np.abs(x).max()), 1e-6)),
    }


ws = openpyxl.load_workbook(RAW / "dl" / "Acoustic_Measurements.xlsx", read_only=True, data_only=True).worksheets[0]
xl = [list(r) for r in ws.iter_rows(values_only=True)]
header, xl = xl[0], [r for r in xl[1:] if r[4] not in (None, "")]
print(f"CAP xlsx header {header[:7]} rows {len(xl)}")
wavs = sorted(p for p in (RAW / "extracted" / "measured_calls").rglob("*") if p.suffix.lower() == ".wav")
by_stem = {p.stem: p for p in wavs}
by_key = collections.defaultdict(list)
for p in wavs:
    by_key[key_of(p.stem)].append(p)
assert all(len(v) == 1 for v in by_key.values()) and None not in by_key, "ambiguous <TYPE>_<n> keys"

if OUT.exists():
    shutil.rmtree(OUT)
(OUT / "audio").mkdir(parents=True)
(OUT / "exemplars_25").mkdir()
rows, extra, conflicts, unmatched_x = [], [], [], []
used = set()
stats = collections.Counter()
fmt = collections.Counter()
for r in xl:
    sex, age, indiv, call, fname = (str(v).strip() if v is not None else "" for v in r[:5])
    p = by_stem.get(fname)
    how = "exact"
    if p is None:
        cand = by_key.get(key_of(fname), [])
        p = cand[0] if cand else None
        how = "type+number"
    if p is None or call not in CALL_MAP:
        unmatched_x.append((fname, call))
        continue
    used.add(p)
    stats[f"match_{how}"] += 1
    wav_ind = p.stem.rsplit("_", 1)[-1].lower()
    xl_file_ind = fname.rsplit("_", 1)[-1].lower()
    conflict = int(wav_ind != indiv.lower())
    if how != "exact" or conflict:
        conflicts.append(f"xlsx file `{fname}` (indiv column `{indiv}`) <-> wav `{p.name}`")
    clip_id = p.stem
    c = convert(p, OUT / "audio" / f"{clip_id}.wav")
    fmt[(c["sr"], c["channels"])] += 1
    md = num(r[6])
    rows.append(
        {
            "clip_id": clip_id,
            "path": f"audio/{clip_id}.wav",
            "call_type": CALL_MAP[call],
            "individual": indiv,
            "group": indiv,
            "duration_s": f"{c['dur']:.4f}",
            "orig_sr": c["sr"],
            "source_file": p.name,
        }
    )
    extra.append(
        {
            "clip_id": clip_id,
            "call_original": call,
            "sex": sex,
            "age": age,
            "xlsx_file": fname,
            "match": how,
            "individual_in_wav_name": wav_ind,
            "individual_conflict": conflict,
            "n_elements": r[5],
            "measured_call_duration_s": "" if md is None else md,
            "peak_dbfs": f"{c['peak']:.1f}",
            "source_saturated_samples": c["n_sat"],
            "resample_clipped_samples": c["n_over"],
        }
    )
    stats["source_saturated_clips"] += int(c["n_sat"] > 0)
    stats["resample_clipped_clips"] += int(c["n_over"] > 0)
unmatched_w = [p.name for p in wavs if p not in used]
write_manifest(OUT / "manifest.csv", rows)
write_manifest(OUT / "manifest_extra.csv", extra, list(extra[0].keys()))

# 25 one-per-type exemplars (24 files: cough cough and pip share one file) -> separate folder, not in manifest.csv
ex_rows = []
ex_fmt = collections.Counter()
for p in sorted(q for q in (RAW / "extracted" / "25_calls").rglob("*") if q.suffix.lower() == ".wav"):
    abbr = "_".join(re.findall(r"\(([A-Z]+)\)", p.stem))
    name = re.sub(r"\s*\([A-Z]+\)", "", p.stem).strip().lower().replace("whhistle", "whistle")
    call_type = re.sub(r"[^a-z]+", "_", name).strip("_")
    c = convert(p, OUT / "exemplars_25" / f"{abbr}.wav")
    ex_fmt[(c["sr"], c["channels"])] += 1
    ex_rows.append(
        {
            "clip_id": abbr,
            "path": f"exemplars_25/{abbr}.wav",
            "call_type": call_type,
            "duration_s": f"{c['dur']:.4f}",
            "source_file": p.name,
        }
    )
write_manifest(OUT / "exemplars_25" / "exemplars.csv", ex_rows, ["clip_id", "path", "call_type"])
ex_types = {e["call_type"] for e in ex_rows}
missing_in_ex = sorted(set(CALL_MAP.values()) - ex_types)

table = count_table(rows)
dsum = duration_summary(rows)
md = np.array([e["measured_call_duration_s"] for e in extra if e["measured_call_duration_s"] != ""], dtype=float)
fd = np.array([float(r["duration_s"]) for r, e in zip(rows, extra, strict=True) if e["measured_call_duration_s"] != ""])
ratio = f"measured call duration (xlsx) median {np.median(md):.3f} s vs file duration median {np.median(fd):.3f} s; median call/file ratio {np.median(md / fd):.2f}"
demo = collections.defaultdict(set)
for e, r in zip(extra, rows, strict=True):
    demo[r["individual"]].add((e["sex"], e["age"]))
ind_ct = collections.Counter((r["individual"], r["call_type"]) for r in rows)
types = [k for k, _ in collections.Counter(r["call_type"] for r in rows).most_common()]
inds = sorted(demo)
mat = ["| individual (sex, age) | " + " | ".join(types) + " | total |", "|---|" + "---:|" * (len(types) + 1)]
for i in inds:
    d = "; ".join(f"{s}, {a}" for s, a in sorted(demo[i]))
    mat.append(
        f"| {i} ({d}) | "
        + " | ".join(str(ind_ct.get((i, t), 0)) for t in types)
        + f" | {sum(ind_ct.get((i, t), 0) for t in types)} |"
    )
print("CAP stats", dict(stats), "formats", dict(fmt), "exemplar formats", dict(ex_fmt))
print("CAP unmatched xlsx rows:", unmatched_x, "; wav files without xlsx row:", unmatched_w)
print("CAP name/individual conflicts:\n  " + "\n  ".join(conflicts))
print("CAP " + dsum)
print("CAP " + ratio)
print("CAP_TABLE\n" + table)
print("\n".join(mat))
print("CAP exemplars:", [(e["clip_id"], e["call_type"], e["duration_s"]) for e in ex_rows])

nl = chr(10)
readme = f"""# bearded_capuchin — call-type (repertoire) validation set

Bearded capuchin (*Sapajus libidinosus*) calls, 10 measured call types from {len(inds)} individuals of one wild group.

- Source: Dryad doi:10.5061/dryad.nvx0k6dsn, licence **CC0 1.0**; public version download
  `https://datadryad.org/api/v2/versions/155085/download` (no token needed).
  Paper: Lisboa, Mendes, Silveira & Aguiar 2021, Folia Primatol. 92:151-163, doi:10.1159/000517917.
- Files used: `measured_calls.rar` (389 single-call WAVs), `Acoustic_Measurements.xlsx` (sheet 1: sex, age, indiv, call,
  file, measurements), `25_calls.rar` (exemplars). The compute nodes have no unrar/7z/bsdtar; `25_calls.rar` was
  extracted with `libarchive-c` (system libarchive 3.6), `measured_calls.rar` needed the 7-Zip binary bundled in the
  PyPI package `py7zz` (libarchive failed on it), both installed in the job's throwaway venv.
- Built by `scripts/perch2/repertoire/build_bearded_capuchin.py` (job `jobs/perch2/repertoire_ingest.sh`,
  STAGE=capprobe then STAGE=capuchin).

## Format
`audio/<clip_id>.wav`: mono, 16-bit PCM, 32 kHz (soxr VHQ from 44.1 kHz). `clip_id` = WAV file stem
(`<TYPE>_<n>_<individual>`). `manifest.csv`: clip_id, path, call_type, individual, group, duration_s, orig_sr,
source_file; `individual` = `group` = the xlsx `indiv` column. `manifest_extra.csv`: original call name, sex, age, the
xlsx file name, how it was matched, individual token of the WAV name, number of elements and the authors' measured
call duration, level / saturation counts.
`exemplars_25/`: the 24 files of `25_calls.rar` (25 call types, one example each; cough cough and pip share one file),
converted the same way, listed in `exemplars_25/exemplars.csv` (clip_id, path, call_type). They are **not** in
`manifest.csv`. It is not documented whether an exemplar is cut from the same recording as a measured call.
Measured types without an exemplar of the same name: {missing_in_ex or "none"}.

## Label mapping
`call_type` is the xlsx `call` column in snake case: {", ".join(f"`{k}` -> {v}" for k, v in CALL_MAP.items())}.
The file-name prefix (ACN, CN, C, DHIP, FAWS, G, HIP, REC, S, T) agrees with it for every clip.

## Matching file names to the xlsx
{stats["match_exact"]} of {len(xl)} xlsx `file` values equal a WAV stem exactly. The other {stats["match_type+number"]} were matched on
`<TYPE>_<number>` (unique in both lists); in these, and in any row where the WAV name carries another individual token
than the `indiv` column, the names disagree (`individual_conflict` in `manifest_extra.csv`; the `indiv` column is used):
{nl.join("- " + c for c in conflicts)}

Unmatched xlsx rows: {unmatched_x or "none"}. WAV files without an xlsx row: {unmatched_w or "none"}.

## Counts
{len(rows)} clips, {len(inds)} individuals.

{table}

{nl.join(mat)}

{dsum}.

## Dropped
Nothing was dropped.

## Caveats
- **Clips are not tightly trimmed.** The deposit's WAVs contain margin around the measured call: {ratio}.
  The files are kept whole (no trimming attempted); the authors' measured call duration is in `manifest_extra.csv`.
- Only {len(inds)} individuals, and call types are very unevenly spread over them (table above): several types come
  from one or two animals, so call type is confounded with caller identity/sex/age and an individual-disjoint split
  leaves some types without one side.
- Source formats (sample rate, channels): {dict(fmt)}. Clips with full-scale samples in the source:
  {stats["source_saturated_clips"]}; clips where resampling overshoot was clipped: {stats["resample_clipped_clips"]}.
- Calls of one type and individual are numbered consecutively and probably come from few recording sessions.
"""
(OUT / "README.md").write_text(readme)
print(f"CAP_DONE {OUT} clips={len(rows)} exemplars={len(ex_rows)}")
