# ruff: noqa: E501
"""Build the duponts_lark_calls call-type validation set (run on Slurm, see jobs/perch2/rana_lark_repertoire_build.sh).

Source: Zenodo 17264917 (CC BY 4.0), `Call.zip`: Call/<ID>/Recordings/<ID>.WAV with
Call/<ID>/Raven Pro Annotations/<ID>.txt (label = last column, as in the record's Technical_validation.R).
One clip per annotated call, 0.1 s padding, mono 32 kHz PCM16.

    python -I duponts_lark_calls_build.py <Call.zip> <Metadata.csv> <Call_binary_matrix.csv> <out_dir>
"""

import collections
import csv
import io
import os
import re
import sys
import zipfile
from fractions import Fraction

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SR = 32000
PAD = 0.1
MARGIN = 0.5
MIN_CLIPS, MIN_GROUPS = 10, 2


def cut(x: np.ndarray, sr: int, begin: float, end: float) -> np.ndarray:
    """Cut [begin-PAD, end+PAD] (clamped) from mono x and resample to SR.

    Returns
    -------
    np.ndarray
        Mono float32 clip at SR.
    """
    dur = len(x) / sr
    t0, t1 = max(0.0, begin - PAD), min(dur, end + PAD)
    w0, w1 = max(0.0, t0 - MARGIN), min(dur, t1 + MARGIN)
    seg = x[int(round(w0 * sr)) : int(round(w1 * sr))]
    if sr != SR:
        fr = Fraction(SR, sr)
        seg = resample_poly(seg, fr.numerator, fr.denominator)
    a = int(round((t0 - w0) * SR))
    n = int(round((t1 - t0) * SR))
    return np.asarray(seg[a : a + n], dtype=np.float32)


def type_key(t: str) -> tuple:
    m = re.fullmatch(r"([A-Za-z]*)(\d+)", t)
    return (m.group(1), int(m.group(2)), "") if m else ("~", 0, t)


def main() -> None:
    zpath, meta_path, matrix_path, out = sys.argv[1:5]
    os.makedirs(os.path.join(out, "audio"), exist_ok=True)
    z = zipfile.ZipFile(zpath)
    names = [n for n in z.namelist() if "__MACOSX" not in n and not n.endswith("/")]
    wavs, raven, audacity = {}, {}, {}
    for n in names:
        parts = n.split("/")
        if len(parts) != 4:
            continue
        _, id_, sub, _ = parts
        if n.lower().endswith(".wav"):
            wavs.setdefault(id_, []).append(n)
        elif sub.lower().startswith("raven"):
            raven.setdefault(id_, []).append(n)
        elif sub.lower().startswith("audacity"):
            audacity.setdefault(id_, []).append(n)
    print(f"zip: {len(wavs)} IDs with WAV, {len(raven)} with Raven table, {len(audacity)} with Audacity labels")
    print(
        "IDs with != 1 wav / raven table:",
        {k: len(v) for k, v in wavs.items() if len(v) != 1},
        {k: len(v) for k, v in raven.items() if len(v) != 1},
    )

    with open(meta_path, encoding="utf-8-sig") as f:
        meta = {
            r["ID"].strip(): {k.strip(): (v or "").strip() for k, v in r.items()}
            for r in csv.DictReader(f, delimiter=";")
        }
    with open(matrix_path, encoding="utf-8-sig") as f:
        matrix = {
            r["ID"]: {k for k, v in r.items() if k not in ("Population", "ID") and v.strip() == "1"}
            for r in csv.DictReader(f)
        }

    ids = sorted(wavs, key=lambda s: int(re.sub(r"\D", "", s) or 0))
    headers = collections.Counter()
    dropped = collections.Counter()
    src_info = collections.Counter()
    raw_labels = collections.Counter()
    aud_mismatch = []
    matrix_mismatch = []
    rows = []
    shown = 0
    peak_clipped = 0
    rec_dur = {}
    for id_ in ids:
        if id_ not in raven:
            dropped[f"recording without Raven table ({id_})"] += 1
            continue
        anns = []
        for tname in sorted(raven[id_]):
            text = z.read(tname).decode("utf-8-sig", errors="replace")
            if shown < 3:
                print(f"--- example Raven table {tname}\n{text[:900]}")
                if id_ in audacity:
                    print(
                        f"--- example Audacity labels {audacity[id_][0]}\n"
                        f"{z.read(audacity[id_][0]).decode('utf-8-sig', errors='replace')[:400]}"
                    )
                shown += 1
            lines = [ln for ln in text.splitlines() if ln.strip()]
            if not lines:
                continue
            hdr = [h.strip() for h in lines[0].split("\t")]
            headers[tuple(hdr)] += 1
            ib = next(i for i, h in enumerate(hdr) if h.lower().startswith("begin time"))
            ie = next(i for i, h in enumerate(hdr) if h.lower().startswith("end time"))
            isel = hdr.index("Selection") if "Selection" in hdr else None
            seen = set()
            for k, ln in enumerate(lines[1:], 1):
                c = ln.split("\t")
                sel = c[isel].strip() if isel is not None else str(k)
                if sel in seen:  # one row per Raven view (Waveform / Spectrogram)
                    dropped["duplicate view row"] += 1
                    continue
                seen.add(sel)
                lab = c[len(hdr) - 1].strip() if len(c) >= len(hdr) else ""
                raw_labels[lab] += 1
                anns.append((int(sel) if sel.isdigit() else k, lab, float(c[ib]), float(c[ie])))
        if id_ in audacity:
            n_aud = sum(
                1
                for ln in z.read(audacity[id_][0]).decode("utf-8-sig", errors="replace").splitlines()
                if ln.strip() and not ln.startswith("\\")
            )
            if n_aud != len(anns):
                aud_mismatch.append((id_, len(anns), n_aud))
        types_here = {a[1] for a in anns if a[1]}
        if id_ in matrix and matrix[id_] != types_here:
            matrix_mismatch.append((id_, sorted(types_here - matrix[id_]), sorted(matrix[id_] - types_here)))
        if not anns:
            dropped[f"recording with empty Raven table ({id_})"] += 1
            continue
        raw = z.read(wavs[id_][0])
        subtype = sf.info(io.BytesIO(raw)).subtype
        x, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
        del raw
        src_info[(sr, x.shape[1], subtype)] += 1
        x = x.mean(axis=1)
        dur = len(x) / sr
        rec_dur[id_] = dur
        m = meta.get(id_, {})
        if not m:
            dropped[f"note: ID missing from Metadata.csv ({id_}) (kept)"] += 0
        for sel, lab, b, e in sorted(anns):
            if not lab:
                dropped["empty label"] += 1
                continue
            if not e > b:
                dropped["end <= begin"] += 1
                continue
            if b >= dur:
                dropped["annotation starts after end of audio"] += 1
                continue
            y = cut(x, sr, b, e)
            if np.abs(y).max(initial=0.0) > 1.0:
                peak_clipped += 1
            cid = f"{id_}_s{sel:03d}_{re.sub(r'[^A-Za-z0-9]+', '-', lab)}"
            rel = f"audio/{cid}.wav"
            sf.write(os.path.join(out, rel), y, SR, subtype="PCM_16")
            rows.append(
                {
                    "clip_id": cid,
                    "path": rel,
                    "call_type": lab,
                    "individual": id_,
                    "group": id_,
                    "duration_s": f"{len(y) / SR:.4f}",
                    "orig_sr": sr,
                    "source_file": wavs[id_][0],
                    "in_benchmark": "",
                    "population": m.get("Population", ""),
                    "recording_date": m.get("Date", ""),
                    "recorder": m.get("Recorder", ""),
                    "begin_s": f"{b:.4f}",
                    "end_s": f"{e:.4f}",
                    "annot_duration_s": f"{e - b:.4f}",
                }
            )
        del x

    assert len({r["clip_id"] for r in rows}) == len(rows), "clip ids not unique"
    by_type = collections.defaultdict(list)
    for r in rows:
        by_type[r["call_type"]].append(r)
    bench = {t for t, rs in by_type.items() if len(rs) >= MIN_CLIPS and len({r["group"] for r in rs}) >= MIN_GROUPS}
    for r in rows:
        r["in_benchmark"] = str(r["call_type"] in bench)
    with open(os.path.join(out, "manifest.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    def table(types: list[str]) -> str:
        lines = [
            "| call type | clips | distinct groups (males) | populations | in_benchmark |",
            "|---|---|---|---|---|",
        ]
        for t in types:
            rs = by_type[t]
            lines.append(
                f"| {t} | {len(rs)} | {len({r['group'] for r in rs})} | "
                f"{len({r['population'] for r in rs})} | {t in bench} |"
            )
        return "\n".join(lines)

    all_types = sorted(by_type, key=type_key)
    bench_types = sorted(bench, key=type_key)
    rest = [t for t in all_types if t not in bench]
    n_bench = sum(len(by_type[t]) for t in bench_types)
    bench_groups = {r["group"] for t in bench_types for r in by_type[t]}
    rest_single_group = sum(1 for t in rest if len({r["group"] for r in by_type[t]}) < MIN_GROUPS)
    rest_few = sum(1 for t in rest if len(by_type[t]) < MIN_CLIPS)
    durs = np.array([float(r["duration_s"]) for r in rows])
    ann_df = np.array([float(r["annot_duration_s"]) for r in rows])
    q = lambda a: ", ".join(f"{v:.3f}" for v in np.percentile(a, [0, 5, 50, 95, 100]))  # noqa: E731
    short = sum(1 for v in ann_df if v < 0.05)
    long_ = sum(1 for v in ann_df if v > 5.0)
    rd = np.array(list(rec_dur.values()))
    drop_lines = "\n".join(f"- {k}: {v}" for k, v in sorted(dropped.items()) if v) or "- nothing"
    pops = collections.Counter(r["population"] for r in rows)
    readme = f"""# duponts_lark_calls — call-type (repertoire) validation set

Dupont's lark (*Chersophilus duponti*) calls, one clip per annotated call.

- Source: "A large-scale acoustic dataset of a passerine with spatially variable vocal behavior: fine-scale
  annotations of song and call types", Zenodo, doi:10.5281/zenodo.17264917, https://zenodo.org/records/17264917
- Licence: CC BY 4.0 (attribute the Zenodo record)
- Files used: `Call.zip`, `Metadata.csv`, `Call_binary_matrix.csv` (`Song.zip` was not downloaded)
- Built by `scripts/perch2/repertoire/duponts_lark_calls_build.py` (job `jobs/perch2/rana_lark_repertoire_build.sh`)

## Source structure
`Call/<ID>/Recordings/<ID>.WAV` (one recording per calling male, IDs `DL_C<n>`), with
`Call/<ID>/Raven Pro Annotations/<ID>.txt` (used) and `Call/<ID>/Audacity Annotations/<ID>.txt` (same calls as an
Audacity label track; only used as a count check). {len(wavs)} recordings; decoded format (sample rate, channels,
subtype): {dict(src_info)}; recording length, s (min, median, max): {rd.min():.1f}, {np.median(rd):.1f}, {rd.max():.1f}.
Raven table header(s): {"; ".join("`" + " | ".join(h) + "` x" + str(n) for h, n in headers.items())}.

## Label mapping
- `call_type` = last column of the Raven table, verbatim (this is what the record's `Technical_validation.R`
  uses to build `Call_binary_matrix.csv`). {len(by_type)} distinct labels.
- `individual` = `group` = recording/male ID (`DL_C<n>`; the record describes them as 97 calling males, one
  recording each). Split by `group`.
- Extra columns: `in_benchmark`, `population` (1-20, from `Metadata.csv`), `recording_date`, `recorder`,
  `begin_s`, `end_s`, `annot_duration_s` (annotation in the source WAV, before padding).
- Each annotation becomes one clip `[begin - 0.1 s, end + 0.1 s]` (clamped to the file), averaged to mono,
  resampled to 32 kHz (scipy `resample_poly`), 16-bit PCM.

## Counts
{len(rows)} clips, {len(by_type)} call types, {len({r["group"] for r in rows})} groups (males),
{len(pops)} populations.

Benchmark = call types with >= {MIN_CLIPS} clips and >= {MIN_GROUPS} distinct groups: **{len(bench_types)} types,
{n_bench} clips, {len(bench_groups)} groups** (`in_benchmark == True`).

{table(bench_types)}

Not in the benchmark: {len(rest)} types, {len(rows) - n_bench} clips ({rest_few} types with < {MIN_CLIPS} clips,
{rest_single_group} types found in a single male). Full table:

{table(rest)}

Clip duration incl. padding, s (min, p5, median, p95, max): {q(durs)}.
Annotated call duration, s (min, p5, median, p95, max): {q(ann_df)}.
Annotations shorter than 0.05 s: {short}; longer than 5 s: {long_}.

## Dropped
{drop_lines}

## Checks against the record
- Types per ID vs `Call_binary_matrix.csv`: {len(matrix_mismatch)} ID(s) differ
  {("(ID, only in Raven table, only in matrix): " + str(matrix_mismatch[:20])) if matrix_mismatch else ""}
- Number of Raven selections vs Audacity labels: {len(aud_mismatch)} ID(s) differ
  {("(ID, raven, audacity): " + str(aud_mismatch[:20])) if aud_mismatch else ""}
- IDs missing from `Metadata.csv`: {sorted(set(rows_id for rows_id in {r["group"] for r in rows} if rows_id not in meta))}

## Caveats
- Call types are strongly tied to population/locality (the dataset's point is geographic variation): many
  types occur in one or two populations, so a male-level split still leaves population-level leakage; the
  `population` column allows a stricter split.
- "Male" identity is one recording at one location/date; the same bird recorded twice would appear as two IDs.
- Field recordings from two recorder models (`recorder` column); clips keep the full band and any background
  (other birds, wind, overlapping songs).
- Clips are short (see the duration quantiles above); most models need them zero-padded or looped.
- Source recordings are 44.1 kHz 24-bit, partly stereo (channels were averaged), so clips were downsampled to
  32 kHz (content above 16 kHz is removed).
- {peak_clipped} clip(s) had |sample| > 1 after resampling and were clipped by the PCM16 conversion.
"""
    with open(os.path.join(out, "README.md"), "w") as f:
        f.write(readme)

    print("raven headers:", dict(headers))
    print("source audio (sr, ch, subtype):", dict(src_info))
    print("dropped:", dict(dropped))
    print("matrix mismatches:", matrix_mismatch)
    print("audacity count mismatches:", aud_mismatch)
    print("labels:", dict(sorted(raw_labels.items(), key=lambda kv: type_key(kv[0]))))
    print("LARK all call types\n" + table(all_types))
    print("LARK benchmark call types\n" + table(bench_types))
    print("clip duration q:", q(durs), "| annotation duration q:", q(ann_df), "| <0.05 s:", short, "| >5 s:", long_)
    print(
        f"LARK DONE clips={len(rows)} types={len(by_type)} groups={len({r['group'] for r in rows})} "
        f"bench_types={len(bench_types)} bench_clips={n_bench} bench_groups={len(bench_groups)}"
    )


if __name__ == "__main__":
    main()
