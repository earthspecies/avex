# ruff: noqa: DOC201, E501
"""Plains zebra call-type validation set from the Dryad deposit doi:10.5061/dryad.v9s4mw73w (CC0).

Input: <raw_dir>/dryad_*.zip (public version download, fetched by probe_zebra.sh), which holds
2_Data_Script_Vocal_Repertoire.zip with 686 trimmed call WAVs and `info_file.csv` (filename;label).
Usage: build_plains_zebra.py <raw_dir> <out_dir>
"""

from __future__ import annotations

import collections
import csv
import io
import re
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import count_table, duration_summary, to_mono_32k, write_manifest, write_wav16  # noqa: E402

LABEL_MAP = {"snort": "snort", "softsnort": "softsnort", "squeal": "squeal", "whinnie": "quagga_quagga"}
AUDIO_DIR = "spectrogram_based_analyses/spectrogram_based_clustering/audio/"

RE_PILANESBERG = re.compile(r"^(\d{8})_(\d{4})_(\d{4})_([a-z]+)_e(\d+)_([a-z]+)$")
RE_KNUTHENBORG = re.compile(r"^(snort_soft|squeal)_(?:(simple|pls|lf)_)?([a-z]+)_(\d+)_(\d{4})_([a-z]+)_(\w+)$")
RE_NUM_BOUT = re.compile(r"^(\d{2})(\d{3})\.(\d{2})\.whinnie\.trim$")
RE_NUM = re.compile(r"^(\d{2})(\d{3})\.([a-z]+)\.trim$")


def parse_name(stem: str) -> dict:
    """Infer source, individual and leakage group from the three file-name conventions in the deposit."""
    m = RE_PILANESBERG.match(stem)
    if m:  # <date>_<file no>_<recorder file>_<type>_e<element>_<quality>
        return {
            "source": "dated_recording",
            "individual": "",
            "group": f"rec_{m[1]}_{m[2]}_{m[3]}",
            "quality": m[6],
            "subtype": "",
        }
    m = RE_KNUTHENBORG.match(stem)
    if m:  # <type>_<subtype>_<animal name | inc>_<n>_<MMDD>_<quality>_<recorder file>
        name = m[3]
        ind = "" if name == "inc" else f"kn_{name}"
        grp = ind or f"kn_unknown_{m[5]}_{m[7]}"
        return {"source": "named_animal", "individual": ind, "group": grp, "quality": m[6], "subtype": m[2] or ""}
    m = RE_NUM_BOUT.match(stem)
    if m:  # 84<bout>.<element>.whinnie.trim
        return {"source": "numbered_trim", "individual": "", "group": f"num_{m[1]}{m[2]}", "quality": "", "subtype": ""}
    m = RE_NUM.match(stem)
    if m:  # <2-digit prefix><3-digit call no>.<type>.trim
        return {"source": "numbered_trim", "individual": "", "group": f"num_{m[1]}", "quality": "", "subtype": ""}
    return {"source": "unparsed", "individual": "", "group": f"file_{stem}", "quality": "", "subtype": ""}


RAW, OUT = Path(sys.argv[1]), Path(sys.argv[2])
outer_path = sorted(RAW.glob("dryad_*.zip"))[0]
outer = zipfile.ZipFile(outer_path)
inner = zipfile.ZipFile(io.BytesIO(outer.read("2_Data_Script_Vocal_Repertoire.zip")))
members = {i.filename: i for i in inner.infolist() if not i.is_dir()}
info_name = next(n for n in members if n.endswith("spectrogram_based_clustering/data/info_file.csv"))
labels = {
    r["filename"]: r["label"]
    for r in csv.DictReader(io.StringIO(inner.read(info_name).decode("utf-8-sig")), delimiter=";")
}
feat_name = next(n for n in members if n.endswith("feature_based_input.csv"))
feat = {r["file"]: r["type"] for r in csv.DictReader(io.StringIO(inner.read(feat_name).decode("utf-8-sig")))}
audio = sorted(n for n in members if AUDIO_DIR in n and n.lower().endswith(".wav"))
print(
    f"ZEBRA {outer_path.name}: {len(audio)} wav, info_file labels {len(labels)} {dict(collections.Counter(labels.values()))}, "
    f"feature table rows {len(feat)}"
)
gcs_list = RAW / "gcs_listing_zebra_descriptions.txt"
gcs40 = (
    {ln.strip().rsplit("/", 1)[-1] for ln in gcs_list.read_text().splitlines() if ln.strip().lower().endswith(".wav")}
    if gcs_list.exists()
    else set()
)

if OUT.exists():
    shutil.rmtree(OUT)
(OUT / "audio").mkdir(parents=True)
rows, extra = [], []
stats = collections.Counter()
fmt = collections.Counter()
seen = set()
for n in audio:
    base = n.rsplit("/", 1)[-1]
    stem = base.rsplit(".", 1)[0]
    raw_label = labels.get(base)
    if raw_label not in LABEL_MAP:
        stats[f"dropped_label_{raw_label}"] += 1
        continue
    x, sr = sf.read(io.BytesIO(inner.read(n)), dtype="float64", always_2d=True)
    fmt[(sr, x.shape[1])] += 1
    if x.shape[0] == 0:
        stats["dropped_empty"] += 1
        continue
    peak = float(np.abs(x).max())
    n_sat = int(np.sum(np.abs(x) >= 32767 / 32768))
    mono = x.mean(axis=1)
    y = to_mono_32k(mono, sr)
    clip_id = re.sub(r"[^A-Za-z0-9_-]", "_", stem)
    assert clip_id.lower() not in seen, clip_id
    seen.add(clip_id.lower())
    n_over = write_wav16(OUT / "audio" / f"{clip_id}.wav", y)
    p = parse_name(stem.lower() if not stem[0].isdigit() else stem)
    stats[f"source_{p['source']}"] += 1
    rows.append(
        {
            "clip_id": clip_id,
            "path": f"audio/{clip_id}.wav",
            "call_type": LABEL_MAP[raw_label],
            "individual": p["individual"],
            "group": p["group"],
            "duration_s": f"{len(y) / 32000:.4f}",
            "orig_sr": sr,
            "source_file": base,
        }
    )
    extra.append(
        {
            "clip_id": clip_id,
            "label_original": raw_label,
            "name_convention": p["source"],
            "subtype": p["subtype"],
            "quality": p["quality"],
            "channels": x.shape[1],
            "in_feature_table": int(base in feat),
            "in_beans_pro_zebra_description": int(base in gcs40),
            "peak_dbfs": f"{20 * np.log10(max(peak, 1e-6)):.1f}",
            "source_saturated_samples": n_sat,
            "resample_clipped_samples": n_over,
        }
    )
    stats["written"] += 1
    stats["source_saturated_clips"] += int(n_sat > 0)
    stats["resample_clipped_clips"] += int(n_over > 0)
    stats["stereo_downmixed"] += int(x.shape[1] > 1)
write_manifest(OUT / "manifest.csv", rows)
write_manifest(OUT / "manifest_extra.csv", extra, list(extra[0].keys()))

table = count_table(rows)
dsum = duration_summary(rows)
conv = collections.Counter((e["name_convention"], r["call_type"]) for e, r in zip(extra, rows, strict=True))
conv_groups = collections.defaultdict(set)
for e, r in zip(extra, rows, strict=True):
    conv_groups[e["name_convention"]].add(r["group"])
conv_lines = ["| file-name convention | call_type | clips |", "|---|---|---:|"] + [
    f"| {k[0]} | {k[1]} | {v} |" for k, v in sorted(conv.items())
]
gsz = collections.Counter(r["group"] for r in rows)
big = ", ".join(f"{g} ({c})" for g, c in gsz.most_common(8))
n_feat = sum(e["in_feature_table"] for e in extra)
n_gcs = sum(e["in_beans_pro_zebra_description"] for e in extra)
inds = sorted({r["individual"] for r in rows if r["individual"]})
print("ZEBRA stats", dict(stats), "formats (sr, channels):", dict(fmt))
print("ZEBRA " + dsum)
print("ZEBRA groups per convention:", {k: len(v) for k, v in conv_groups.items()}, "largest groups:", big)
print("ZEBRA_TABLE\n" + table)
print("\n".join(conv_lines))

readme = f"""# plains_zebra — call-type (repertoire) validation set

Plains zebra (*Equus quagga*) calls, four call types.

- Source: Dryad doi:10.5061/dryad.v9s4mw73w ("Data from: Vocalizations in the plains zebra (Equus quagga)"), licence **CC0 1.0**.
  Paper: Xie, Daunay, Petersen & Briefer 2024, R. Soc. Open Sci., doi:10.1098/rsos.240477.
- Route: the GCS copy used by alp-data (`gs://esp-data-ingestion/beans-pro/v0.1.0/raw/zebra_descriptions/`) holds only the
  40-clip BEANS-Pro subset (10 per call type). The per-file Dryad endpoint (`/api/v2/files/3252931/download`) answered
  401 without a token, but the public version download `https://datadryad.org/api/v2/versions/300706/download`
  returned the full deposit (185 MB zip) without authentication; that file was used.
  {n_gcs} of the 40 BEANS-Pro clips are among the files here (flag `in_beans_pro_zebra_description` in `manifest_extra.csv`):
  **exclude them if this set is used next to the BEANS-Pro zebra tasks.**
- Audio: `2_Data_Script_Vocal_Repertoire.zip/data_script_vocal_repertoire/{AUDIO_DIR}` ({len(audio)} trimmed call WAVs).
- Built by `scripts/perch2/repertoire/build_plains_zebra.py` (job `jobs/perch2/repertoire_ingest.sh`, STAGE=zebra).

## Format
`audio/<clip_id>.wav`: mono, 16-bit PCM, 32 kHz (soxr VHQ), the authors' trimmed call, nothing added or cut.
`clip_id` = original file stem with `.` replaced by `_`. `manifest.csv`: clip_id, path, call_type, individual, group,
duration_s, orig_sr, source_file. `manifest_extra.csv`: original label, file-name convention, squeal subtype and quality
tokens from the file name, channel count, membership of the authors' feature table, level / saturation counts.

## Label mapping
Labels come from `spectrogram_based_clustering/data/info_file.csv` (`filename;label`), which covers every audio file and
agrees with the type token in each file name: `snort` -> snort, `softsnort` -> softsnort, `squeal` -> squeal,
`whinnie` -> **quagga_quagga** (the paper's "quagga-quagga" call; `whinny` in the feature table). Class names follow
the alp-data `zebra-description` split.

## Counts
{len(rows)} clips, {len(gsz)} groups, {len(inds)} named individuals.

{table}

The paper reports 678 calls (117 quagga-quagga, 204 snort, 161 squeal, 196 soft snort); the deposit contains
{len(rows)} labelled clips (7 more quagga-quagga, 1 more squeal). The deposit does not say which were left out of the
paper, so all are kept. The authors' `feature_based_input.csv` lists {n_feat} of them (`in_feature_table`).

{chr(10).join(conv_lines)}

{dsum}.

## Individual and group (inferred from file names — please read)
The deposit has no per-clip individual/recording table for this audio folder; `individual` and `group` are parsed from
three file-name conventions:
- `named_animal` — `<type>_<subtype>_<name>_<n>_<MMDD>_<quality>_<recorder file>.WAV` (safari-park recordings with animal
  names; the individuality tables of the deposit list these names as IDs at Knuthenborg). `individual` = `kn_<name>`,
  `group` = individual. Name `inc` (unknown animal): `individual` empty, `group` = `kn_unknown_<MMDD>_<recorder file>`.
  An unknown animal may be one of the named ones.
- `dated_recording` — `<YYYYMMDD>_<file no>_<recorder file>_softsnort_e<k>_<quality>.wav`: individual unknown,
  `group` = the recording (`rec_<date>_<file no>_<recorder file>`).
- `numbered_trim` — `<PP><NNN>.<type>.trim.wav`: individual unknown, `group` = `num_<PP>` (the 2-digit prefix,
  assumed to be a recording/session index — an assumption, not documented by the authors). All quagga-quagga clips
  are `84<BBB>.<EE>.whinnie.trim.wav`; for these `group` = `num_84<BBB>` (the bout; `<EE>` = element within the bout).
  **All {sum(1 for r in rows if r["call_type"] == "quagga_quagga")} quagga_quagga clips share the prefix 84**, so they may come from one session or very few
  animals; bout-level groups are the finest safe unit, not a guarantee of independent individuals.
Groups per convention: { ({k: len(v) for k, v in conv_groups.items()}) }. Largest groups: {big}.
Call type is confounded with source: see the table above (e.g. quagga_quagga only in `numbered_trim`).

## Dropped
Nothing: {dict((k, v) for k, v in stats.items() if k.startswith("dropped")) or "no clip was dropped"}.

## Caveats
- Source formats (sample rate, channels): {dict(fmt)}; {stats["stereo_downmixed"]} stereo files were averaged to mono.
- Clips with full-scale samples in the source: {stats["source_saturated_clips"]}; clips where resampling overshoot was
  clipped: {stats["resample_clipped_clips"]}.
- Quality tokens other than `good` (e.g. `middle`) are kept; see `manifest_extra.csv`.
- snort and softsnort are acoustically close (the paper reports the weakest separation for them).
"""
(OUT / "README.md").write_text(readme)
print(f"ZEBRA_DONE {OUT} clips={len(rows)}")
