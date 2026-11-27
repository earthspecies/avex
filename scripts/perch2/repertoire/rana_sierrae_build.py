"""Build the rana_sierrae call-type validation set (run on Slurm, see jobs/perch2/rana_lark_repertoire_build.sh).

Source: Lapp & Kitzes, rana_sierrae_2022.zip (Zenodo 10161619 mirror of Dryad doi:10.5061/dryad.9s4mw6mn3, CC0).
One clip per Raven selection box (annotation column `annotation`), 0.1 s padding, mono 32 kHz PCM16.

    python -I rana_sierrae_build.py <rana_sierrae_2022.zip> <out_dir> <tmp_dir>
"""

import collections
import csv
import io
import os
import re
import subprocess
import sys
import zipfile
from fractions import Fraction

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SR = 32000
PAD = 0.1
MARGIN = 0.5  # extra context resampled and then trimmed, so the filter never sees a hard edge
TYPES = ["A", "B", "C", "D", "E"]
TYPE_DESC = {
    "A": "primary 'meow'",
    "B": "stuttered",
    "C": "chuck",
    "D": "short downward note",
    "E": "frequency-modulated",
}


def decode(raw: bytes, name: str, tmp: str) -> tuple[np.ndarray, int, str]:
    """Decode an audio file to float32 (frames, channels); libsndfile first, ffmpeg as fallback.

    Returns
    -------
    tuple[np.ndarray, int, str]
        Samples, sample rate and the decoder used.
    """
    try:
        x, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
        return x, sr, "libsndfile"
    except Exception:
        src = os.path.join(tmp, "in_" + os.path.basename(name))
        dst = src + ".wav"
        with open(src, "wb") as f:
            f.write(raw)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", src, dst], check=True)
        x, sr = sf.read(dst, dtype="float32", always_2d=True)
        os.remove(src)
        os.remove(dst)
        return x, sr, "ffmpeg"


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


def main() -> None:
    zpath, out, tmp = sys.argv[1], sys.argv[2], sys.argv[3]
    os.makedirs(os.path.join(out, "audio"), exist_ok=True)
    os.makedirs(tmp, exist_ok=True)
    z = zipfile.ZipFile(zpath)
    names = [n for n in z.namelist() if "__MACOSX" not in n and not n.endswith("/")]
    mp3s = {os.path.basename(n): n for n in names if n.lower().endswith(".mp3")}
    tables = sorted(n for n in names if n.endswith(".selections.txt"))
    print(f"zip: {len(mp3s)} mp3, {len(tables)} selection tables")

    raw_labels = collections.Counter()
    headers = collections.Counter()
    dropped = collections.Counter()
    decoders = collections.Counter()
    src_info = collections.Counter()
    rows = []
    n_boxes = 0
    n_tables_with_boxes = 0
    peak_clipped = 0
    for t in tables:
        stem = os.path.basename(t).replace(".Table.1.selections.txt", "")
        mp3 = stem + ".mp3"
        text = z.read(t).decode("utf-8-sig")
        recs = list(csv.DictReader(io.StringIO(text), delimiter="\t"))
        headers[tuple(recs[0].keys()) if recs else tuple(text.strip().split("\t"))] += 1
        if not recs:
            continue
        n_tables_with_boxes += 1
        m = re.search(r"_(\d{8})_(\d{6})_", stem)
        date, hhmmss = m.group(1), m.group(2)
        keep = []
        seen = set()
        for r in recs:
            sel = r["Selection"].strip()
            if sel in seen:  # same selection listed once per Raven view
                dropped["duplicate view row"] += 1
                continue
            seen.add(sel)
            n_boxes += 1
            lab_raw = (r.get("annotation") or "").strip()
            raw_labels[lab_raw] += 1
            lab = lab_raw.upper()
            letters = re.findall(r"[A-Z]", lab)
            if lab in TYPES:
                pass
            elif lab == "X":
                dropped["X (uncertain type)"] += 1
                continue
            elif lab == "":
                dropped["empty annotation"] += 1
                continue
            elif len(letters) > 1 and set(letters) <= set(TYPES + ["X"]):
                dropped["more than one type in one box"] += 1
                continue
            else:
                dropped[f"unrecognised annotation {lab_raw!r}"] += 1
                continue
            b, e = float(r["Begin Time (s)"]), float(r["End Time (s)"])
            if not e > b:
                dropped["end <= begin"] += 1
                continue
            keep.append((int(sel), lab, b, e))
        if not keep:
            continue
        if mp3 not in mp3s:
            dropped["mp3 missing"] += len(keep)
            continue
        x, sr, dec = decode(z.read(mp3s[mp3]), mp3, tmp)
        decoders[dec] += 1
        src_info[(sr, x.shape[1], round(len(x) / sr, 2))] += 1
        x = x.mean(axis=1)
        dur = len(x) / sr
        for sel, lab, b, e in sorted(keep):
            if b >= dur:
                dropped["box starts after end of audio"] += 1
                continue
            y = cut(x, sr, b, e)
            if np.abs(y).max(initial=0.0) > 1.0:
                peak_clipped += 1
            cid = f"rana_{date}_{hhmmss}_s{sel:03d}_{lab}"
            rel = f"audio/{cid}.wav"
            sf.write(os.path.join(out, rel), y, SR, subtype="PCM_16")
            rows.append(
                {
                    "clip_id": cid,
                    "path": rel,
                    "call_type": lab,
                    "individual": "",
                    "group": date,
                    "duration_s": f"{len(y) / SR:.4f}",
                    "orig_sr": sr,
                    "source_file": "mp3/" + mp3,
                    "begin_s": f"{b:.4f}",
                    "end_s": f"{e:.4f}",
                    "box_duration_s": f"{e - b:.4f}",
                }
            )

    assert len({r["clip_id"] for r in rows}) == len(rows), "clip ids not unique"
    with open(os.path.join(out, "manifest.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # ---- alternative benchmark: non-overlapping 2 s windows with exactly one call type
    lab_name = next(n for n in names if n.endswith("labels_2s.csv"))
    win_rows = []
    win_stats = collections.Counter()
    for r in csv.DictReader(io.StringIO(z.read(lab_name).decode("utf-8-sig"))):
        s = float(r["start_time"])
        if s not in (0.0, 2.0, 4.0, 6.0, 8.0):
            continue
        win_stats["non-overlapping windows"] += 1
        present = [t for t in TYPES if int(float(r[t])) == 1]
        has_x = int(float(r["X"])) == 1
        if not present and not has_x:
            win_stats["no call"] += 1
        elif len(present) == 1 and not has_x:
            d = re.search(r"_(\d{8})_", r["audio_file"]).group(1)
            win_rows.append({"file": "mp3/" + r["audio_file"], "start": int(s), "call_type": present[0], "date": d})
        elif len(present) > 1:
            win_stats["more than one type (dropped)"] += 1
        else:
            win_stats["X present (dropped)"] += 1
    with open(os.path.join(out, "windows_2s.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file", "start", "call_type", "date"])
        w.writeheader()
        w.writerows(win_rows)

    # ---- tables
    def table(items: list[dict], key_g: str) -> str:
        lines = ["| call type | description | clips | distinct groups (dates) |", "|---|---|---|---|"]
        for t in TYPES:
            sub = [r for r in items if r["call_type"] == t]
            lines.append(f"| {t} | {TYPE_DESC[t]} | {len(sub)} | {len({r[key_g] for r in sub})} |")
        lines.append(f"| total | | {len(items)} | {len({r[key_g] for r in items})} |")
        return "\n".join(lines)

    clip_table = table(rows, "group")
    win_table = table(win_rows, "date").replace("clips", "windows")
    durs = np.array([float(r["duration_s"]) for r in rows])
    boxd = np.array([float(r["box_duration_s"]) for r in rows])
    q = lambda a: ", ".join(f"{v:.3f}" for v in np.percentile(a, [0, 5, 50, 95, 100]))  # noqa: E731
    per_date = collections.Counter(r["group"] for r in rows)
    date_type = collections.defaultdict(collections.Counter)
    for r in rows:
        date_type[r["group"]][r["call_type"]] += 1
    dt_lines = ["| date | " + " | ".join(TYPES) + " | total |", "|---|" + "---|" * (len(TYPES) + 1)]
    for d in sorted(per_date):
        dt_lines.append(f"| {d} | " + " | ".join(str(date_type[d][t]) for t in TYPES) + f" | {per_date[d]} |")
    drop_lines = "\n".join(f"- {k}: {v}" for k, v in sorted(dropped.items())) or "- nothing"
    raw_lines = ", ".join(f"`{k}`: {v}" for k, v in sorted(raw_labels.items()))
    readme = f"""# rana_sierrae — call-type (repertoire) validation set

Sierra Nevada yellow-legged frog (*Rana sierrae*) underwater vocalisations, one clip per annotated call.

- Paper: Lapp et al. 2024, Am. Nat., doi:10.1086/729422
- Data: Lapp & Kitzes 2023, doi:10.5061/dryad.9s4mw6mn3 — downloaded from the Zenodo mirror
  https://zenodo.org/records/10161619 (`rana_sierrae_2022.zip`)
- Licence: CC0 1.0
- Built by `scripts/perch2/repertoire/rana_sierrae_build.py` (job `jobs/perch2/rana_lark_repertoire_build.sh`)

## Source
{len(mp3s)} ten-second MP3s (first 10 s of a 1-minute recording every 15 minutes, 20-26 June 2022, one underwater
AudioMoth, one lake) and one Raven selection table per MP3 ({len(tables)} tables, {n_tables_with_boxes} with at least
one box, {n_boxes} boxes in total). Decoded source audio (sample rate, channels, seconds): {dict(src_info)};
decoder: {dict(decoders)}.

## Label mapping
The label is the `annotation` column of the Raven tables (table header:
`{" | ".join(next(iter(headers)))}`; {len(headers)} distinct header(s)). Raw values found: {raw_lines}.
Kept: A ({TYPE_DESC["A"]}), B ({TYPE_DESC["B"]}), C ({TYPE_DESC["C"]}), D ({TYPE_DESC["D"]}),
E ({TYPE_DESC["E"]}). Each kept box becomes one clip `[begin - 0.1 s, end + 0.1 s]` (clamped to the file),
averaged to mono, resampled to 32 kHz (scipy `resample_poly`), written as 16-bit PCM.

## Clips per call type
{clip_table}

Clip duration incl. padding, s (min, p5, median, p95, max): {q(durs)}.
Annotated box duration, s (min, p5, median, p95, max): {q(boxd)}.

Clips per date and call type:

{chr(10).join(dt_lines)}

## Dropped
{drop_lines}

## manifest.csv
`clip_id, path, call_type, individual, group, duration_s, orig_sr, source_file` plus `begin_s, end_s,
box_duration_s` (the Raven box in the source MP3, before padding). `individual` is empty (callers are not
identified). `group` = recording date (YYYYMMDD from the file name); split by it.

## windows_2s.csv (alternative benchmark)
From `labels_2s.csv` (2 s windows with 0.5 s hop): only the non-overlapping windows starting at 0, 2, 4, 6, 8 s
that contain exactly one of A-E and no X. Columns `file, start, call_type, date`; no audio was cut for it (cut
`[start, start+2]` from the source MP3). Of {win_stats["non-overlapping windows"]} non-overlapping windows:
{win_stats["no call"]} without any call, {win_stats["more than one type (dropped)"]} with more than one type,
{win_stats["X present (dropped)"]} with X; kept {len(win_rows)}:

{win_table}

## Caveats
- One recorder, one lake, one week: "group = date" only separates days; consecutive days share the same
  individuals, chorus and background, so leakage between groups is reduced but not removed.
- Calls overlap in time (chorus): a clip cut around one box can contain parts of neighbouring calls of another
  type. Boxes also carry a frequency range (not used; the clip is full band).
- Calls are low-frequency (the Raven boxes inspected lie roughly between 0.4 and 1.5 kHz); the source MP3s are
  already 32 kHz mono, so no resampling was applied.
- Box length varies a lot: some boxes (mostly type C, a few A/E) span a whole call series of 5-10 s, while the
  median box is under 0.5 s. Filter on `box_duration_s` if single notes are wanted.
- Source is MP3; decoders may shift the audio by a few tens of ms relative to the Raven times (the 0.1 s
  padding absorbs this).
- Class imbalance is strong (see table).
- {peak_clipped} clip(s) had |sample| > 1 in the decoded MP3 (source already clipped) and were clipped again by the
  PCM16 conversion.
"""
    with open(os.path.join(out, "README.md"), "w") as f:
        f.write(readme)

    print("raw annotation values:", dict(raw_labels))
    print("dropped:", dict(dropped))
    print("source audio (sr, ch, s):", dict(src_info), "decoders:", dict(decoders))
    print("RANA clips per call type\n" + clip_table)
    print("RANA 2 s windows\n" + win_table, dict(win_stats))
    print("clip duration q:", q(durs), "| box duration q:", q(boxd))
    print(f"RANA DONE clips={len(rows)} windows={len(win_rows)}")


if __name__ == "__main__":
    main()
