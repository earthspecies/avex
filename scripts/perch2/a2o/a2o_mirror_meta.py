# ruff: noqa: E501
"""Characterise the A2O mirror (gs://esp-data-ingestion/a2o/magpie_v1/<recording_id>/<offset_s>.flac) on a CPU node.

* every clip: FLAC STREAMINFO from the first 8 KiB (GCS range read): sample rate, channels, frames -> duration
* every recording id: A2O API GET /audio_recordings/<id> (public metadata, no auth): recorded_date (UTC), site_id
  (= A2O point / sensor), duration, sample rate, timezone, canonical file name
* every site (point): GET /sites/<id>: name, lat/lon (A2O publishes these obfuscated), region_id, timezone
* every region (A2O "site", e.g. Bowra): GET /regions/<id>: name
State is derived from the point's timezone (Brisbane=QLD, Sydney/Canberra=NSW/ACT, Melbourne=VIC, Hobart=TAS,
Adelaide/Broken_Hill=SA or far-west NSW, Darwin=NT, Perth=WA).

Usage: python a2o_mirror_meta.py <mirror list> <out dir>
Writes <out>/mirror_clips.parquet (one row per clip, with recording/site/region metadata) and <out>/mirror_summary.json.
"""

import json
import struct
import sys
import threading
import time
import urllib.parse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import polars as pl
import requests

API = "https://api.acousticobservatory.org"
lst, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
paths = [x.strip() for x in open(lst) if x.strip()]
_tok = {"t": "", "exp": 0.0}
_lock = threading.Lock()
_loc = threading.local()


def token() -> str:
    with _lock:
        if time.time() > _tok["exp"] - 120:
            r = requests.get("http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token",
                             headers={"Metadata-Flavor": "Google"}, timeout=30).json()
            _tok.update(t=r["access_token"], exp=time.time() + float(r.get("expires_in", 600)))
        return _tok["t"]


def sess() -> requests.Session:
    if not hasattr(_loc, "s"):
        _loc.s = requests.Session()
    return _loc.s


def flac_info(path: str) -> dict:
    b, _, o = path[5:].partition("/")
    for attempt in range(4):
        try:
            r = sess().get(f"https://storage.googleapis.com/{b}/{urllib.parse.quote(o, safe='/')}",
                           headers={"Authorization": f"Bearer {token()}", "Range": "bytes=0-8191"}, timeout=60)
            r.raise_for_status()
            h = r.content
            assert h[:4] == b"fLaC", h[:4]
            si = h[8:8 + 34]  # first metadata block = STREAMINFO
            x = int.from_bytes(si[10:18], "big")
            sr, ch, frames = x >> 44, ((x >> 41) & 7) + 1, x & ((1 << 36) - 1)
            return {"path": path, "sr": sr, "channels": ch, "frames": frames, "clip_s": frames / sr if sr else None, "bytes_total": int(r.headers.get("Content-Range", "/0").split("/")[-1])}
        except Exception as exc:  # noqa: BLE001
            if attempt == 3:
                return {"path": path, "sr": None, "channels": None, "frames": None, "clip_s": None, "bytes_total": None, "error": repr(exc)[:200]}
            time.sleep(2 ** attempt)


def api(kind: str, i: int) -> dict:
    for attempt in range(5):
        try:
            r = sess().get(f"{API}/{kind}/{i}", timeout=60)
            if r.status_code == 200:
                return r.json()["data"]
            if r.status_code in (401, 403, 404):
                return {"_status": r.status_code}
        except Exception:  # noqa: BLE001
            pass
        time.sleep(2 ** attempt)
    return {"_status": "failed"}


t0 = time.time()
with ThreadPoolExecutor(32) as ex:
    clips = list(ex.map(flac_info, paths))
print(f"headers: {len(clips)} in {time.time() - t0:.0f}s; errors {sum(1 for c in clips if c.get('error'))}", flush=True)
rids = sorted({int(p.split("/")[-2]) for p in paths})
with ThreadPoolExecutor(4) as ex:  # polite to the public API
    recs = dict(zip(rids, ex.map(lambda i: api("audio_recordings", i), rids), strict=True))
print(f"recordings: {len(recs)}; failed {sum(1 for r in recs.values() if '_status' in r)} ({time.time() - t0:.0f}s)", flush=True)
sids = sorted({r["site_id"] for r in recs.values() if "site_id" in r})
with ThreadPoolExecutor(4) as ex:
    sites = dict(zip(sids, ex.map(lambda i: api("sites", i), sids), strict=True))
regs = sorted({s.get("region_id") for s in sites.values() if s.get("region_id")})
with ThreadPoolExecutor(4) as ex:
    regions = dict(zip(regs, ex.map(lambda i: api("regions", i), regs), strict=True))
STATE = {"Australia/Brisbane": "QLD", "Australia/Sydney": "NSW/ACT", "Australia/Canberra": "NSW/ACT", "Australia/Melbourne": "VIC",
         "Australia/Hobart": "TAS", "Australia/Adelaide": "SA", "Australia/Broken_Hill": "NSW (far west)", "Australia/Darwin": "NT",
         "Australia/Perth": "WA", "Australia/Lindeman": "QLD", "Australia/Lord_Howe": "NSW"}
rows = []
for c in clips:
    rid = int(c["path"].split("/")[-2])
    off = float(c["path"].rsplit("/", 1)[1][:-5])
    r = recs.get(rid, {})
    s = sites.get(r.get("site_id"), {})
    g = regions.get(s.get("region_id"), {})
    tz = (s.get("timezone_information") or {}).get("identifier") or r.get("recorded_date_timezone")
    rows.append({**{k: c.get(k) for k in ("path", "sr", "channels", "frames", "clip_s", "bytes_total")}, "error": c.get("error"),
                 "recording_id": rid, "offset_s": off, "recorded_date_utc": r.get("recorded_date"), "rec_duration_s": r.get("duration_seconds"),
                 "rec_sr": r.get("sample_rate_hertz"), "canonical_file_name": r.get("canonical_file_name"), "timezone": tz,
                 "utc_offset_s": (s.get("timezone_information") or {}).get("utc_offset"),
                 "point_id": r.get("site_id"), "point_name": s.get("name"), "lat": s.get("latitude"), "lon": s.get("longitude"),
                 "location_obfuscated": s.get("location_obfuscated"), "region_id": s.get("region_id"), "region_name": g.get("name"),
                 "state": STATE.get(tz or "", tz)})
df = pl.DataFrame(rows, infer_schema_length=None)
df.write_parquet(out / "mirror_clips.parquet")
ok = df.filter(pl.col("clip_s").is_not_null())
summ = {
    "clips": len(df), "clips_ok": len(ok), "hours": ok["clip_s"].sum() / 3600, "recordings": df["recording_id"].n_unique(),
    "clip_s": dict(Counter(round(x, 1) for x in ok["clip_s"].to_list()).most_common(10)), "sr": dict(Counter(ok["sr"].to_list())),
    "channels": dict(Counter(ok["channels"].to_list())), "points": df["point_id"].n_unique(), "regions": df["region_id"].n_unique(),
    "states_hours": {k: round(v / 3600, 1) for k, v in ok.group_by("state").agg(pl.col("clip_s").sum()).iter_rows()},
    "date_range_utc": [df["recorded_date_utc"].min(), df["recorded_date_utc"].max()],
    "years": dict(sorted(Counter((x or "????")[:4] for x in df.unique("recording_id")["recorded_date_utc"].to_list()).items())),
    "months": dict(sorted(Counter((x or "???????")[5:7] for x in df.unique("recording_id")["recorded_date_utc"].to_list()).items())),
    "clips_per_recording": dict(sorted(Counter(df.group_by("recording_id").len()["len"].to_list()).items())),
    "offsets_top": dict(Counter(df["offset_s"].to_list()).most_common(12)),
    "api_failed_recordings": [k for k, v in recs.items() if "_status" in v][:50],
    "hours_per_region_top": [(k, round(v / 3600, 1)) for k, v in ok.group_by("region_name").agg(pl.col("clip_s").sum()).sort("clip_s", descending=True).iter_rows()][:80],
}
json.dump(summ, open(out / "mirror_summary.json", "w"), indent=1, default=str)
print(json.dumps(summ, indent=1, default=str))
print("META_DONE")
