# ruff: noqa: DOC201, E501
"""Regional PAM (passive acoustic monitoring) soundscapes -> pseudolabelled training windows, generic over sources.

Question: does fine-tuning our best bird model on pseudolabelled soundscapes from a TARGET REGION improve soundscape
detection there (BirdSet UHH for Hawaii, HSN/SNE for California)? Pipeline, all steps resumable:

  manifest SRC        (CPU, avex env)  one row per audio file: key, source, site, lat/lon, elevation, local + UTC start,
                      duration, source URL, GCS path, in_scope (deployment filter), selected (<= MAX_HOURS cap), rank
                      (dose order). -> ROOT/SRC/manifest.parquet (+ manifest_summary.json)
  download SRC K W    (CPU, avex env)  INGEST: worker K of W over NSHARDS shards of the selected files: fetch, store
                      the original bytes unchanged at INGEST/SRC/raw/<site>/<original name>, and a 32 kHz mono 16-bit FLAC
                      (polyphase resample) at INGEST/SRC/audio_32k/<site>/<stem>.flac. Per shard a record
                      ROOT/SRC/download/shard_NNNN.parquet (key, ok, duration, original SR/channels/format, sha1, error);
                      incremental and resumable (ok files are skipped; LIMIT_HOURS can be raised later).
  ingest_manifest SRC (CPU, avex env)  manifest of the ingested files (site, lat/lon, timestamps, duration, original SR,
                      both GCS paths) -> INGEST/SRC/manifest.parquet + NFS copy ROOT/SRC/ingest_manifest.parquet, and a
                      decode/duration/sha1 check of VERIFY random files -> ROOT/SRC/ingest_summary.json.
  infer SRC K W       (GPU, avex env)  XenoMAE multi-head checkpoint (CKPT, with config.yml and multihead_label_maps.json
                      beside it; scripts/perch2/xenomae_pseudolabels.py:load_model) on 5 s windows, hop 2.5 s, of every
                      downloaded file; sigmoid >= KEEP stored sparsely per shard in ROOT/SRC/scores_xm/scores_NNNN.npz
                      (keys, n_windows, dur, ok, win, cls, prob; the XC pseudolabel format plus keys).
  build SRC THR       (CPU, sound-event-detection env: geopandas + alp-data GBIFConverter)
                      * geo prior: iNaturalist geomodel 2.35 range maps (the rule of the XC/iNat pseudolabels), evaluated
                        at each recorder's coordinates; GEO_STRICT=1 also drops species WITHOUT a range map (in a known
                        region "no map" means "unknown here"; the XC rule fails open).
                      * events at THR (runs of windows >= THR, xenomae_pseudolabels._events) ->
                        ROOT/SRC/events_xm_thrTTT/part_NNNN.parquet (key, begin, end, species, score; BirdCODE schema)
                      * stats_xm_thrTTT.json: hours, windows with a detection, events per hour, species, top species,
                        per site, geo removals.
                      * training stores (one per dose arm, ARMS="100,500,all" hours; nested: files are taken in
                        `rank` order round-robin over sites, so the 100 h files are inside the 500 h ones):
                        ROOT/SRC/store_xm_thrTTT_<arm>/{meta.json, files.json, windows.npz}: non-overlapping 10 s
                        windows (file index, start) and per 5 s half the geo-filtered probabilities (sparse, >= KEEP).
                        Read by avex/data/pam_store.py through the existing ss_store option of the train collater (5/10 s
                        windows are read from the 32 kHz FLACs in GCS, or from a node-local copy; nothing large on NFS).
  calib               (GPU, avex env)  threshold of CKPT whose window-level precision on POW-test_5s + Dartmouth dev
                      matches BirdCODE@0.40 (same protocol and BirdCODE target as scripts/perch2/birdcode_eval_endpoints.py,
                      which calibrated the earlier XenoMAE run to 0.17). -> ROOT/calibration_<run>.json

Sources (SOURCES below): upper_waiakea (Hugging Face imageomics/upper-waiakea-PAM, 19 SongMeter Micro 2, Jan 2025),
s2l (NASA ORNL DAAC Soundscapes-to-Landscapes, Sonoma County; needs an Earthdata login in ~/.netrc on the Slurm nodes),
a2o (Australian Acoustic Observatory 10 s clips already in GCS, magpie-probe selected; `register` replaces `download`).

Env: ROOT (~/esp-data-dev/perch2/pam), INGEST (gs://esp-data-ingestion), NSHARDS (64), MAX_HOURS (2000), THREADS, CKPT,
     KEEP (0.05), HOP (2.5), BATCH (128), FORMAT (flac), ARMS, GEO_STRICT (1), SPECIES_ALLOW (optional regional checklist), LIMIT_HOURS (only the first N hours of the
     selection in dose order - round robin over sites, weighted-random within a site - are ingested / scored; staged
     ingests and smoke tests).
"""

from __future__ import annotations

import datetime as dt
import glob
import hashlib
import io
import json
import os
import random
import re
import sys
import threading
import time
import urllib.parse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(os.path.expanduser(os.environ.get("ROOT", "~/esp-data-dev/perch2/pam")))
INGEST = os.environ.get("INGEST", "gs://esp-data-ingestion").rstrip("/")
NSHARDS = int(os.environ.get("NSHARDS", "64"))
MAX_HOURS = float(os.environ.get("MAX_HOURS", "2000"))
LIMIT_HOURS = float(os.environ.get("LIMIT_HOURS", "0"))
SR = 32000
WIN_S, HOP_S = 5.0, float(os.environ.get("HOP", "2.5"))
WIN, HOP = int(SR * WIN_S), int(SR * HOP_S)
KEEP = float(os.environ.get("KEEP", "0.05"))
FORMAT = os.environ.get("FORMAT", "flac")
CKPT = os.environ.get("CKPT", "")
SEED = 20261130


# ============================================================================================ sources
class HawaiiUW:
    """imageomics/upper-waiakea-PAM: Upper Waiakea Forest Reserve kipuka, Hawaii Island (CC BY 4.0).

    19 recorders (SongMeter Micro 2, 24 kHz mono 16-bit WAV, mostly 1 h files, schedule 05:00-19:00 local),
    deployed 21/22 Jan 2025, retrieved 28 Jan 2025. File names carry local time (HST, UTC-10).
    in_scope: recorded on/after the deployment date and at least 60 s long (drops the short office tests of 21 Jan).
    """

    name = "upper_waiakea"
    repo = "imageomics/upper-waiakea-PAM"
    utc_offset_h = -10.0
    # USGS 3DEP elevation (epqs.nationalmap.gov) at the recorder coordinates, m; None where the service gave no value.
    elevation = {"k00": 1502, "k03": 1647, "k04": 1704, "k07": 1724, "k08": 1709, "k10": 1745, "k11": 1734, "k15": 1744,
                 "k17": 1719, "k18": 1714, "k22": 1513, "k23": 1525, "k25": 1796, "k26": 1825, "k27": 1778}

    def rows(self) -> list[dict]:
        import csv

        import requests

        base = f"https://huggingface.co/datasets/{self.repo}"
        meta = {r["recorder_id"]: r for r in csv.DictReader(io.StringIO(requests.get(f"{base}/resolve/main/kipuka_metadata.csv", timeout=60).text))}
        top = requests.get(f"https://huggingface.co/api/datasets/{self.repo}/tree/main", timeout=60).json()
        out = []
        for d in [x["path"] for x in top if x["type"] == "directory"]:
            m = meta.get(d, {})
            files = requests.get(f"https://huggingface.co/api/datasets/{self.repo}/tree/main/{d}/Data", timeout=60).json()
            dep = dt.datetime.strptime(m["deployment_date"], "%d-%b-%Y").date() if m.get("deployment_date") else None
            for f in files:
                g = re.search(r"([^/]+)_(\d{8})_(\d{6})\.wav$", f["path"], re.I)
                if not g:
                    continue
                t = dt.datetime.strptime(g.group(2) + g.group(3), "%Y%m%d%H%M%S")
                dur = max(0.0, (int(f["size"]) - 512) / 48000.0)  # 24 kHz mono 16-bit; exact value from the download
                lat = float(m["latitude"]) if m.get("latitude") else None
                lon = float(m["longitude"]) if m.get("longitude") else None
                pid = m.get("point_id") or ""
                out.append({
                    "file_id": Path(f["path"]).stem, "site": d, "point_id": pid, "lat": lat, "lon": lon,
                    "elevation_m": self.elevation.get(pid), "coord_source": "kipuka_metadata.csv" if lat is not None else "none",
                    "start_local": t, "utc_offset_h": self.utc_offset_h, "duration_s": dur,
                    "src_url": f"{base}/resolve/main/{urllib.parse.quote(f['path'])}", "src_bytes": int(f["size"]),
                    "in_scope": bool(dep is not None and t.date() >= dep and dur >= 60 and lat is not None),
                    "weight": 1.0,
                })
        return out

    def session(self):  # noqa: ANN201
        import requests

        return requests.Session()

    def fetch(self, row: dict, session) -> bytes:  # noqa: ANN001
        r = session.get(row["src_url"], timeout=600)
        r.raise_for_status()
        return r.content


def utm_to_latlon(e: float, n: float, zone: int) -> tuple[float, float]:
    """WGS84 UTM (northern hemisphere) -> (lat, lon) in degrees (Snyder's series; < 1 m error)."""
    import math

    a, f, k0 = 6378137.0, 1 / 298.257223563, 0.9996
    e2 = f * (2 - f)
    ep2 = e2 / (1 - e2)
    x, mu = e - 500000.0, n / k0 / (a * (1 - e2 / 4 - 3 * e2**2 / 64 - 5 * e2**3 / 256))
    e1 = (1 - math.sqrt(1 - e2)) / (1 + math.sqrt(1 - e2))
    p1 = (mu + (3 * e1 / 2 - 27 * e1**3 / 32) * math.sin(2 * mu) + (21 * e1**2 / 16 - 55 * e1**4 / 32) * math.sin(4 * mu)
          + (151 * e1**3 / 96) * math.sin(6 * mu) + (1097 * e1**4 / 512) * math.sin(8 * mu))
    c1, t1 = ep2 * math.cos(p1) ** 2, math.tan(p1) ** 2
    n1 = a / math.sqrt(1 - e2 * math.sin(p1) ** 2)
    r1 = a * (1 - e2) / (1 - e2 * math.sin(p1) ** 2) ** 1.5
    d = x / (n1 * k0)
    lat = p1 - (n1 * math.tan(p1) / r1) * (d**2 / 2 - (5 + 3 * t1 + 10 * c1 - 4 * c1**2 - 9 * ep2) * d**4 / 24
                                          + (61 + 90 * t1 + 298 * c1 + 45 * t1**2 - 252 * ep2 - 3 * c1**2) * d**6 / 720)
    lon = (d - (1 + 2 * t1 + c1) * d**3 / 6 + (5 - 2 * c1 + 28 * t1 - 3 * c1**2 + 8 * ep2 + 24 * t1**2) * d**5 / 120) / math.cos(p1)
    return math.degrees(lat), (zone - 1) * 6 - 180 + 3 + math.degrees(lon)


class S2L:
    """NASA ORNL DAAC Acoustic_Data_SonomaCounty_CA_2341 (Soundscapes to Landscapes; doi:10.3334/ORNLDAAC/2341).

    887,931 one-minute WAVs (16-bit mono; AudioMoth 48 kHz, LG smartphones 44.1 kHz), 1 min of every 10, 3-5 day
    deployments, breeding seasons (mid-March to mid-July) 2017-2022. A SITE is <device>_<begin_date> (user guide; 1,399
    sites from 122 devices); file names carry LOCAL start time (<device>_<begin_date>_<YYYY-MM-DD_hh-mm>.wav).
    Metadata: bioacoustic-ssl metadata/nasa_s2l.parquet, copied to ROOT/s2l/nasa_s2l.parquet. Coordinates:
    s2l_sites.csv granule (UTM 10N easting/northing; withheld where the landowner did not agree) fetched to
    ROOT/s2l/s2l_sites.csv; sites without coordinates get the Sonoma County centroid (range prior at county level).
    Subsample (MAX_HOURS): equal hours per site (water-filling), within a site weighted sampling without replacement
    (Efraimidis-Spirakis) with time-of-day weight 04:00-11:59 x2, 12:00-19:59 x1, night x0.5.
    Access: earthaccess login from the existing ~/.netrc (never read here). Measured 2026-11-30 from a t4 node: 1 / 4 /
    16 / 32 parallel GETs = 5 / 19 / 50 / 105 MB/s, no 429/503/401 -> run at 16 concurrent downloads in total.
    """

    name = "s2l"
    tz = "America/Los_Angeles"
    centroid = (38.52, -122.92)
    sites_url = "https://data.ornldaac.earthdata.nasa.gov/protected/biodiversity/Acoustic_Data_SonomaCounty_CA/data/s2l_sites.csv"
    _login_lock = threading.Lock()

    def session(self):  # noqa: ANN201
        """earthaccess-authenticated requests session (login from the existing ~/.netrc; credentials never touched here)."""
        import earthaccess

        with self._login_lock:
            if earthaccess.__store__ is None:
                earthaccess.login(strategy="netrc", persist=False)
            return earthaccess.get_requests_https_session()

    def _sites(self) -> dict[str, tuple[float, float, str]]:
        f = ROOT / "s2l" / "s2l_sites.csv"
        if not f.exists():
            r = self.session().get(self.sites_url, timeout=120)
            r.raise_for_status()
            f.write_bytes(r.content)
            gcs_upload(f"{INGEST}/s2l/raw/s2l_sites.csv", r.content, "text/csv")
        out = {}
        for row in pl.read_csv(f, infer_schema_length=0).iter_rows(named=True):
            try:
                e, n = float(row["easting"]), float(row["northing"])
                if e > 0 and n > 0:
                    lat, lon = utm_to_latlon(e, n, 10)
                    out[row["siteid"]] = (lat, lon, f"s2l_sites.csv ({row.get('location_type')})")
            except (TypeError, ValueError, KeyError):
                continue
        return out

    def rows(self) -> list[dict]:
        from zoneinfo import ZoneInfo

        df = pl.read_parquet(ROOT / "s2l" / "nasa_s2l.parquet")
        df = df.filter(pl.col("granule_ur").str.to_lowercase().str.ends_with(".wav"))
        sites = self._sites()
        tz = ZoneInfo(self.tz)
        out = []
        for gr, link, size in df.select("granule_ur", "data_link", "size_mb").iter_rows():
            fid = gr.split(".", 1)[1].rsplit(".", 1)[0] if "." in gr else gr
            g = re.match(r"^([^_]+)_(\d{6})_(\d{4}-\d{2}-\d{2})_(\d{2})-(\d{2})$", fid)
            if not g:
                continue
            device, site = g.group(1), f"{g.group(1)}_{g.group(2)}"
            t = dt.datetime.strptime(f"{g.group(3)} {g.group(4)}:{g.group(5)}", "%Y-%m-%d %H:%M")
            off = t.replace(tzinfo=tz).utcoffset().total_seconds() / 3600
            lat, lon, csrc = sites.get(site, (*self.centroid, "county_centroid"))
            tod = 2.0 if 4 <= t.hour < 12 else (1.0 if 12 <= t.hour < 20 else 0.5)
            out.append({
                "file_id": fid, "site": site, "point_id": device, "lat": lat, "lon": lon, "elevation_m": None,
                "coord_source": csrc, "start_local": t, "utc_offset_h": off,
                "duration_s": 60.0, "src_url": link, "src_bytes": int(float(size) * 1e6),
                "in_scope": float(size) > 1.0, "weight": tod,
            })
        return out

    def fetch(self, row: dict, session) -> bytes:  # noqa: ANN001
        r = session.get(row["src_url"], timeout=600, allow_redirects=True)
        if r.status_code in (429, 503):
            raise RuntimeError(f"throttled: HTTP {r.status_code}")
        if r.status_code in (401, 403) or "urs.earthdata.nasa.gov" in r.url:
            raise PermissionError(f"Earthdata login missing/invalid (HTTP {r.status_code} at {urllib.parse.urlparse(r.url).netloc})")
        r.raise_for_status()
        return r.content


class A2O:
    """Australian Acoustic Observatory clips already in GCS (32 kHz mono FLAC, 10 s each), no download needed:
    gs://esp-data-ingestion/a2o/magpie_v1/<recording_id>/<offset_s>.flac and .../a2o/magpie_match_prior/... (the
    union, deduplicated by recording_id/offset). These clips were SELECTED BY A MAGPIE PROBE (magpie-biased).
    Metadata: ROOT/a2o/union_clips.parquet from scripts/perch2/a2o/a2o_mirror_meta.py (FLAC headers + public A2O API:
    recording start, sensor point, its coordinates, region, timezone). A SITE here is the A2O sensor point
    (``p<point_id>``), so the range prior uses each sensor's coordinates and dose order is round robin over sensors.
    Doohan A2O test set (Zenodo 23108062, scripts/perch2/eval_fastmode.py part a2o): clips from the same A2O recording
    as a test file are out of scope (true duplicate audio is possible: the test 5-min chunk's offset in the 2-h
    recording is not published); same sensor / same region are kept and flagged (test_overlap column).
    Stages: manifest a2o -> register a2o (records instead of download) -> infer -> build.
    """

    name = "a2o"
    prestaged = True
    test_dir = Path(os.path.expanduser("~/esp-data-dev/perch2/eval_data/a2o_doohan"))

    def rows(self) -> list[dict]:
        import csv
        from zoneinfo import ZoneInfo

        df = pl.read_parquet(ROOT / "a2o" / "union_clips.parquet")
        test_rec, test_pts = set(), set()
        for r in csv.DictReader(open(self.test_dir / "hoplite_recordings_metadata.csv")):
            d, f = r["recording"].split("/")
            test_rec.add(int(Path(f).stem.rsplit("_", 1)[1]))
            test_pts.add(int(d.split("_")[1]))
        test_regions = set(df.filter(pl.col("point_id").is_in(list(test_pts)))["region_id"].drop_nulls().to_list())
        test_regions |= self._test_regions(test_pts)
        out = []
        for r in df.iter_rows(named=True):
            if r["clip_s"] is None or r["recorded_date_utc"] is None or r["point_id"] is None:
                continue
            t_utc = dt.datetime.fromisoformat(r["recorded_date_utc"].replace("Z", "+00:00")) + dt.timedelta(seconds=r["offset_s"])
            tz = ZoneInfo(r["timezone"] or "Australia/Brisbane")
            loc = t_utc.astimezone(tz)
            if r["recording_id"] in test_rec:
                ov = "same_recording"
            elif r["point_id"] in test_pts:
                ov = "same_sensor"
            elif r["region_id"] in test_regions:
                ov = "same_site"
            else:
                ov = "none"
            out.append({
                "file_id": f"{r['recording_id']}_{r['offset_s']:g}", "site": f"p{r['point_id']}", "point_id": str(r["point_id"]),
                "lat": r["lat"], "lon": r["lon"], "elevation_m": None,
                "coord_source": "A2O API site (obfuscated)" if r.get("location_obfuscated") else "A2O API site",
                "start_local": loc.replace(tzinfo=None), "utc_offset_h": loc.utcoffset().total_seconds() / 3600,
                "duration_s": float(r["clip_s"]), "src_url": r["path"], "src_bytes": int(r["bytes_total"] or 0),
                "raw_path": r["path"], "gcs_path": r["path"],  # already 32 kHz mono FLAC: originals are used in place
                "in_scope": ov != "same_recording" and float(r["clip_s"]) >= WIN_S, "weight": 1.0,
                "region": r["region_name"], "state": r["state"], "test_overlap": ov,
            })
        return out

    @staticmethod
    def _test_regions(points: set[int]) -> set[int]:
        import requests

        regs = set()
        for p in sorted(points):
            try:
                regs.add(requests.get(f"https://api.acousticobservatory.org/sites/{p}", timeout=60).json()["data"]["region_id"])
            except Exception:  # noqa: BLE001
                pass
        return regs

    def session(self):  # noqa: ANN201
        return None

    def fetch(self, row: dict, session) -> bytes:  # noqa: ANN001
        return gcs_read(row["src_url"])


SOURCES = {c.name: c for c in (HawaiiUW, S2L, A2O)}


def src_dir(src: str) -> Path:
    return ROOT / src


# ============================================================================================ manifest
def _select(rows: list[dict]) -> None:
    """rank (dose order within site) and selected (cap MAX_HOURS, equal hours per site by water-filling)."""
    rng = np.random.default_rng(SEED)
    by_site: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        r["selected"] = False
        r["rank"] = None
        if r["in_scope"]:
            # Efraimidis-Spirakis: key = u ** (1 / w); larger first == weighted sampling without replacement
            r["_key"] = float(rng.random()) ** (1.0 / max(1e-6, r["weight"]))
            by_site[r["site"]].append(r)
    for lst in by_site.values():
        lst.sort(key=lambda r: -r["_key"])
    hours = {s: sum(r["duration_s"] for r in lst) / 3600 for s, lst in by_site.items()}
    # water-filling: per-site quota q such that sum(min(hours_s, q)) == MAX_HOURS
    if sum(hours.values()) <= MAX_HOURS:
        quota = {s: h for s, h in hours.items()}
    else:
        lo, hi = 0.0, max(hours.values())
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if sum(min(h, mid) for h in hours.values()) < MAX_HOURS else (lo, mid)
        quota = {s: min(h, hi) for s, h in hours.items()}
    for s, lst in by_site.items():
        acc = 0.0
        for i, r in enumerate(lst):
            if acc + r["duration_s"] > quota[s] * 3600 + 1:  # never exceed the cap
                break
            r["selected"] = True
            r["rank"] = float(i)
            acc += r["duration_s"]
    for r in rows:
        r.pop("_key", None)


def manifest(src: str) -> None:
    S = SOURCES[src]()
    rows = S.rows()
    _select(rows)
    for r in rows:
        r["key"] = f"pam:{src}:{r['file_id']}"
        r["source"] = src
        r["start_utc"] = (r["start_local"] - dt.timedelta(hours=r["utc_offset_h"])).isoformat()
        r["month"] = r["start_local"].month
        r["hour_local"] = r["start_local"].hour
        r["start_local"] = r["start_local"].isoformat()
        # gs://esp-data-ingestion/<source>/raw/<site>/<original file name> (bytes exactly as downloaded) and
        # .../audio_32k/<site>/<stem>.flac (32 kHz mono 16-bit FLAC: what the pipeline and the training store read)
        orig = urllib.parse.unquote(r["src_url"].rsplit("/", 1)[1])
        if not getattr(S, "prestaged", False):  # prestaged sources (a2o) give their own GCS paths
            r["raw_path"] = f"{INGEST}/{src}/raw/{r['site']}/{orig}"
            r["gcs_path"] = f"{INGEST}/{src}/audio_32k/{r['site']}/{Path(orig).stem}.{FORMAT}"
    m = pl.DataFrame(rows, infer_schema_length=None).sort("key")
    extra = [c for c in ("region", "state", "test_overlap") if c in m.columns]  # a2o only
    m = m.select("key", "source", "file_id", "site", "point_id", "lat", "lon", "elevation_m", "coord_source", "start_local",
                 "utc_offset_h", "start_utc", "month", "hour_local", "duration_s", "src_url", "src_bytes", "raw_path", "gcs_path",
                 "in_scope", "selected", "rank", "weight", *extra)
    d = src_dir(src)
    d.mkdir(parents=True, exist_ok=True)
    m.write_parquet(d / "manifest.parquet")
    sel = m.filter(pl.col("selected"))
    summ = {
        "source": src, "files": len(m), "hours": m["duration_s"].sum() / 3600, "in_scope_files": int(m["in_scope"].sum()),
        "in_scope_hours": m.filter(pl.col("in_scope"))["duration_s"].sum() / 3600, "selected_files": len(sel),
        "selected_hours": sel["duration_s"].sum() / 3600, "sites": m["site"].n_unique(), "selected_sites": sel["site"].n_unique(),
        "date_range_local": [m["start_local"].min(), m["start_local"].max()], "src_gb": m["src_bytes"].sum() / 1e9,
        "per_site_selected_hours": {s: round(h / 3600, 2) for s, h in sel.group_by("site").agg(pl.col("duration_s").sum()).iter_rows()},
        "selected_by_month": {int(k): round(v / 3600, 1) for k, v in sel.group_by("month").agg(pl.col("duration_s").sum()).sort("month").iter_rows()},
        "selected_by_hour": {int(k): round(v / 3600, 1) for k, v in sel.group_by("hour_local").agg(pl.col("duration_s").sum()).sort("hour_local").iter_rows()},
        "max_hours": MAX_HOURS,
    }
    for c in extra:  # a2o: hours per region / state / overlap with the Doohan test set (all files and selected)
        summ[f"hours_by_{c}"] = {str(k): round(v / 3600, 2) for k, v in m.group_by(c).agg(pl.col("duration_s").sum()).sort(c).iter_rows()}
        summ[f"files_by_{c}"] = {str(k): int(v) for k, v in m.group_by(c).len().sort(c).iter_rows()}
        summ[f"selected_hours_by_{c}"] = {str(k): round(v / 3600, 2) for k, v in sel.group_by(c).agg(pl.col("duration_s").sum()).sort(c).iter_rows()}
    json.dump(summ, open(d / "manifest_summary.json", "w"), indent=1, default=str)
    print(json.dumps(summ, indent=1, default=str), flush=True)


def _work(src: str) -> pl.DataFrame:
    """Selected files in shard order (row i of the sorted selection belongs to shard i % NSHARDS)."""
    m = pl.read_parquet(src_dir(src) / "manifest.parquet").filter(pl.col("selected")).sort("key")
    m = m.with_row_index("i").with_columns((pl.col("i") % NSHARDS).alias("shard"))
    if LIMIT_HOURS:
        # smoke slice: the first LIMIT_HOURS in dose order, round-robin over sites
        order = _dose_order(m)
        cum = np.cumsum(m["duration_s"].to_numpy()[order]) / 3600
        keep = order[: int(np.searchsorted(cum, LIMIT_HOURS)) + 1]
        m = m[np.sort(keep)]
    return m


def _dose_order(m: pl.DataFrame) -> np.ndarray:
    """Row order for nested dose arms: by rank within site, interleaved over sites (round robin)."""
    site, rank = m["site"].to_list(), m["rank"].to_numpy()
    per = defaultdict(list)
    for i in np.argsort(rank, kind="stable"):
        per[site[i]].append(int(i))
    order, k = [], 0
    lists = [per[s] for s in sorted(per)]
    while any(k < len(x) for x in lists):
        order += [x[k] for x in lists if k < len(x)]
        k += 1
    return np.asarray(order, dtype=np.int64)


# ============================================================================================ GCS helpers
_tok = {"t": "", "exp": 0.0}
_tok_lock = threading.Lock()
_local = threading.local()


def _token() -> str:
    import requests

    with _tok_lock:
        if time.time() > _tok["exp"] - 120:
            r = requests.get("http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token",
                             headers={"Metadata-Flavor": "Google"}, timeout=30).json()
            _tok.update(t=r["access_token"], exp=time.time() + float(r.get("expires_in", 600)))
        return _tok["t"]


def _session():  # noqa: ANN202
    import requests

    s = getattr(_local, "s", None)
    if s is None:
        s = _local.s = requests.Session()
    return s


def _split(path: str) -> tuple[str, str]:
    bucket, _, blob = path[len("gs://"):].partition("/")
    return bucket, blob


def gcs_size(path: str) -> int | None:
    b, o = _split(path)
    r = _session().get(f"https://storage.googleapis.com/storage/v1/b/{b}/o/{urllib.parse.quote(o, safe='')}",
                       headers={"Authorization": f"Bearer {_token()}"}, timeout=60)
    return int(r.json()["size"]) if r.status_code == 200 else None


def gcs_upload(path: str, data: bytes, ctype: str) -> None:
    b, o = _split(path)
    for attempt in range(5):
        try:
            r = _session().post(f"https://storage.googleapis.com/upload/storage/v1/b/{b}/o",
                                params={"uploadType": "media", "name": o}, data=data,
                                headers={"Authorization": f"Bearer {_token()}", "Content-Type": ctype}, timeout=900)
            r.raise_for_status()
            return
        except Exception:  # noqa: BLE001
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)


def gcs_read(path: str) -> bytes:
    b, o = _split(path)
    r = _session().get(f"https://storage.googleapis.com/{b}/{urllib.parse.quote(o, safe='/')}",
                       headers={"Authorization": f"Bearer {_token()}"}, timeout=600)
    r.raise_for_status()
    return r.content


# ============================================================================================ download
def _convert(raw: bytes) -> tuple[bytes, float, int, int]:
    """Decode, mono, polyphase-resample to 32 kHz, encode 16-bit PCM (WAV or FLAC)."""
    from math import gcd

    import soundfile as sf
    from scipy.signal import resample_poly

    a, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
    ch = a.shape[1]
    a = a.mean(1) if ch > 1 else a[:, 0]
    if sr != SR:
        g = gcd(SR, sr)
        a = resample_poly(a, SR // g, sr // g).astype(np.float32)
    a = np.clip(a, -1.0, 32767 / 32768).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, a, SR, format=FORMAT.upper(), subtype="PCM_16")
    return buf.getvalue(), len(a) / SR, int(sr), int(ch)


REC_SCHEMA = {"key": pl.Utf8, "ok": pl.Boolean, "duration_s": pl.Float64, "sr_in": pl.Int64, "ch_in": pl.Int64,
              "subtype_in": pl.Utf8, "format_in": pl.Utf8, "sha1_src": pl.Utf8, "raw_bytes": pl.Int64, "bytes_32k": pl.Int64,
              "error": pl.Utf8, "seconds": pl.Float64}


def _records(src: str, s: int) -> pl.DataFrame | None:
    f = src_dir(src) / "download" / f"shard_{s:04d}.parquet"
    return pl.read_parquet(f) if f.exists() else None


def download(src: str, worker: int, workers: int) -> None:
    """Ingest: raw bytes as downloaded -> raw_path; 32 kHz mono FLAC -> gcs_path. Incremental and resumable: a shard
    record keeps every file's outcome; files already ok are skipped, so raising LIMIT_HOURS later only adds files."""
    import soundfile as sf
    from concurrent.futures import ThreadPoolExecutor

    S = SOURCES[src]()
    m = _work(src)
    d = src_dir(src) / "download"
    d.mkdir(parents=True, exist_ok=True)
    pool = ThreadPoolExecutor(int(os.environ.get("THREADS", "6")))
    print(f"download {src} worker {worker}/{workers}: {len(m)} files in scope ({m['duration_s'].sum() / 3600:.1f} h)", flush=True)
    src_local = threading.local()
    n_auth = [0]

    def one(row: dict) -> dict:
        rec = dict.fromkeys(REC_SCHEMA)
        rec.update(key=row["key"], ok=False)
        t0 = time.time()
        try:
            sess = getattr(src_local, "s", None)
            if sess is None:
                sess = src_local.s = S.session()
            raw_size = gcs_size(row["raw_path"])
            if raw_size:  # raw already ingested (e.g. a crashed run): convert from our copy, not from the source
                raw = gcs_read(row["raw_path"])
            else:
                for attempt in range(4):
                    try:
                        raw = S.fetch(row, sess)
                        break
                    except Exception as exc:  # noqa: BLE001  (incl. a transient 401/403: retried with a fresh session)
                        if attempt == 3 or (isinstance(exc, PermissionError) and attempt >= 1):
                            raise
                        time.sleep(5 * 2 ** attempt)
                        sess = src_local.s = S.session()
                gcs_upload(row["raw_path"], raw, "audio/wav" if row["raw_path"].lower().endswith(".wav") else "application/octet-stream")
            info = sf.info(io.BytesIO(raw))
            rec.update(sha1_src=hashlib.sha1(raw).hexdigest(), raw_bytes=len(raw), subtype_in=info.subtype, format_in=info.format)
            out, dur, sr, ch = _convert(raw)
            del raw
            gcs_upload(row["gcs_path"], out, "audio/wav" if FORMAT == "wav" else "audio/flac")
            rec.update(ok=True, duration_s=dur, sr_in=sr, ch_in=ch, bytes_32k=len(out))
        except PermissionError as exc:
            rec["error"] = f"auth: {exc}"
            n_auth[0] += 1
        except Exception as exc:  # noqa: BLE001
            rec["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
        rec["seconds"] = time.time() - t0
        return rec

    t_all, n_all, b_all = time.time(), 0, 0
    # every pending file of this worker's shards is queued at once (a slow file only delays its own shard's record)
    pending = {}
    for s in range(worker, NSHARDS, workers):
        rows = m.filter(pl.col("shard") == s)
        old = _records(src, s)
        done = set(old.filter(pl.col("ok"))["key"].to_list()) if old is not None else set()
        rows = rows.filter(~pl.col("key").is_in(list(done))).to_dicts()
        if rows:
            pending[s] = (old, [pool.submit(one, r) for r in rows])
    for s, (old, futs) in pending.items():
        t0 = time.time()
        recs = [f.result() for f in futs]
        if n_auth[0] >= 5:  # repeated auth failures: the login is gone, not a single bad file
            print(f"STOP: {n_auth[0]} files failed authentication - check the Earthdata login", flush=True)
            os._exit(3)  # do not wait for the queued downloads
        df = pl.DataFrame(recs, schema=REC_SCHEMA)
        if old is not None:
            df = pl.concat([old.filter(~pl.col("key").is_in(df["key"].to_list())).select(list(REC_SCHEMA)), df])
        tmp = d / f".shard_{s:04d}.tmp.parquet"
        df.write_parquet(tmp)
        os.replace(tmp, d / f"shard_{s:04d}.parquet")
        new = df.filter(pl.col("key").is_in([r["key"] for r in recs]))
        n_all += len(new)
        b_all += int(new["raw_bytes"].fill_null(0).sum())
        print(f"shard {s}: {int(new['ok'].sum())}/{len(new)} ok, {new['duration_s'].fill_null(0).sum() / 3600:.2f} h, "
              f"{time.time() - t0:.0f}s; total {n_all} files {b_all / 1e6 / (time.time() - t_all):.1f} MB/s raw; errors: "
              f"{new.filter(~pl.col('ok'))['error'].head(3).to_list()}", flush=True)


def register(src: str) -> None:
    """Prestaged sources (a2o: 32 kHz mono FLAC already in GCS, used in place): write the per-shard download records
    that infer/build read, from the manifest (durations from the FLAC headers), without fetching or re-encoding."""
    assert getattr(SOURCES[src], "prestaged", False), f"{src} is not prestaged: use download"
    m = _work(src)
    d = src_dir(src) / "download"
    d.mkdir(parents=True, exist_ok=True)
    for s in range(NSHARDS):
        rows = m.filter(pl.col("shard") == s)
        df = pl.DataFrame({"key": rows["key"], "ok": [True] * len(rows), "duration_s": rows["duration_s"],
                           "sr_in": [SR] * len(rows), "ch_in": [1] * len(rows), "subtype_in": ["PCM_16"] * len(rows),
                           "format_in": ["FLAC"] * len(rows), "sha1_src": [None] * len(rows), "raw_bytes": rows["src_bytes"],
                           "bytes_32k": rows["src_bytes"], "error": [None] * len(rows), "seconds": [0.0] * len(rows)}, schema=REC_SCHEMA)
        tmp = d / f".shard_{s:04d}.tmp.parquet"
        df.write_parquet(tmp)
        os.replace(tmp, d / f"shard_{s:04d}.parquet")
    print(f"register {src}: {len(m)} files, {m['duration_s'].sum() / 3600:.1f} h in {NSHARDS} shards", flush=True)


def ingest_manifest(src: str) -> None:
    """Join the manifest with the download records -> the ingest manifest (one row per ingested file: site, lat/lon,
    local/UTC start, duration, original SR/channels/format, raw + 32 kHz GCS paths, sha1 of the original), written to
    ROOT/SRC/ingest_manifest.parquet (NFS) and INGEST/SRC/manifest.parquet; plus a decode check of VERIFY random files."""
    import soundfile as sf

    m = pl.read_parquet(src_dir(src) / "manifest.parquet")
    recs = [pl.read_parquet(f) for f in sorted(glob.glob(str(src_dir(src) / "download" / "shard_*.parquet")))]
    r = pl.concat(recs).filter(pl.col("ok")).drop("ok", "error", "seconds")
    j = m.drop("duration_s").join(r, on="key", how="inner").select(
        "key", "source", "file_id", "site", "point_id", "lat", "lon", "elevation_m", "coord_source", "start_local", "utc_offset_h",
        "start_utc", "month", "hour_local", "duration_s", "sr_in", "ch_in", "format_in", "subtype_in", "raw_bytes", "sha1_src",
        "raw_path", "gcs_path", "src_url", "rank").rename({"gcs_path": "audio_32k_path", "sr_in": "original_sr", "ch_in": "original_channels"})
    out = src_dir(src) / "ingest_manifest.parquet"
    j.write_parquet(out)
    buf = io.BytesIO()
    j.write_parquet(buf)
    gcs_upload(f"{INGEST}/{src}/manifest.parquet", buf.getvalue(), "application/octet-stream")
    summ = {"files": len(j), "hours": j["duration_s"].sum() / 3600, "sites": j["site"].n_unique(),
            "original_sr": dict(Counter(j["original_sr"].to_list())), "original_channels": dict(Counter(j["original_channels"].to_list())),
            "format": dict(Counter((j["format_in"] + "/" + j["subtype_in"]).to_list())), "raw_gb": j["raw_bytes"].sum() / 1e9,
            "months": dict(sorted(Counter(j["month"].to_list()).items())), "years": dict(sorted(Counter([x[:4] for x in j["start_local"].to_list()]).items())),
            "coord_source": dict(Counter(j["coord_source"].to_list())),
            "duplicate_sha1": len(j) - j["sha1_src"].n_unique(), "hours_per_site_min_max": [
                float(j.group_by("site").agg(pl.col("duration_s").sum())["duration_s"].min() / 3600),
                float(j.group_by("site").agg(pl.col("duration_s").sum())["duration_s"].max() / 3600)]}
    checks = []
    rng = random.Random(0)
    for row in rng.sample(j.to_dicts(), min(int(os.environ.get("VERIFY", "12")), len(j))):
        a, sr = sf.read(io.BytesIO(gcs_read(row["audio_32k_path"])), dtype="float32")
        raw = gcs_read(row["raw_path"])
        ri = sf.info(io.BytesIO(raw))
        checks.append({"key": row["key"], "sr_32k": sr, "dur_32k": round(len(a) / sr, 3), "dur_raw": round(ri.frames / ri.samplerate, 3),
                       "sr_raw": ri.samplerate, "sha1_ok": hashlib.sha1(raw).hexdigest() == row["sha1_src"],
                       "rms_dbfs": round(float(10 * np.log10(np.mean(a.astype(np.float64) ** 2) + 1e-12)), 1),
                       "ndim": a.ndim})
    summ["verify"] = checks
    summ["verify_all_ok"] = all(c["sr_32k"] == SR and c["sha1_ok"] and abs(c["dur_32k"] - c["dur_raw"]) < 0.01 and c["ndim"] == 1 for c in checks)
    json.dump(summ, open(src_dir(src) / "ingest_summary.json", "w"), indent=1, default=str)
    print(json.dumps(summ, indent=1, default=str), flush=True)


# ============================================================================================ infer
def _load_xenomae():  # noqa: ANN202
    sys.path.insert(0, str(Path(__file__).parent))
    import xenomae_pseudolabels as xp

    xp.CKPT = CKPT
    return xp.load_model()


def _read_audio(path: str) -> np.ndarray:
    import soundfile as sf

    a, sr = sf.read(io.BytesIO(gcs_read(path)), dtype="float32", always_2d=False)
    if a.ndim == 2:
        a = a.mean(1)
    assert sr == SR, (path, sr)
    return a


def infer(src: str, worker: int, workers: int) -> None:
    from concurrent.futures import ThreadPoolExecutor

    import torch

    sys.path.insert(0, str(Path(__file__).parent))
    from xenomae_pseudolabels import _bounded_map

    torch.backends.cuda.matmul.allow_tf32 = True
    batch = int(os.environ.get("BATCH", "128"))
    m = _work(src)
    d = src_dir(src)
    out_dir = d / os.environ.get("SCORES", "scores_xm")
    out_dir.mkdir(parents=True, exist_ok=True)
    name = "scores_{:04d}.npz"
    # A shard is (re)scored when its file set (selected, in LIMIT_HOURS, ingested ok) differs from the stored one, so
    # growing the ingest only rescans the shards that changed.
    todo = []
    for s in range(worker, NSHARDS, workers):
        rec = _records(src, s)
        if rec is None:
            continue
        okk = set(rec.filter(pl.col("ok"))["key"].to_list())
        rows = m.filter((pl.col("shard") == s) & pl.col("key").is_in(list(okk)))
        if not len(rows):
            continue
        f = out_dir / name.format(s)
        if f.exists() and set(np.load(f)["keys"].tolist()) == set(rows["key"].to_list()):
            continue
        todo.append((s, rows))
    print(f"infer {src} worker {worker}/{workers}: {len(todo)} shards to do", flush=True)
    if not todo:
        return
    model, names = _load_xenomae()
    if not (out_dir / "species.json").exists():
        json.dump(names, open(out_dir / "species.json", "w"))
    pool = ThreadPoolExecutor(int(os.environ.get("THREADS", "4")))
    for s, rows in todo:
        keys, paths = rows["key"].to_list(), rows["gcs_path"].to_list()
        t0 = time.time()
        nwin = np.zeros(len(keys), np.int32)
        dur = np.zeros(len(keys), np.float32)
        ok = np.zeros(len(keys), bool)
        win_l, cls_l, prob_l = [], [], []
        offset = 0

        def safe(i: int):  # noqa: ANN202
            try:
                return _read_audio(paths[i])
            except Exception as exc:  # noqa: BLE001
                return exc

        for i, a in enumerate(_bounded_map(pool, safe, len(keys), 3)):
            if isinstance(a, Exception) or a.size < WIN:
                print("read failed", paths[i], repr(a)[:160], flush=True)
                continue
            n = int((a.size - WIN) // HOP) + 1  # full windows only
            nwin[i], dur[i], ok[i] = n, a.size / SR, True
            view = np.lib.stride_tricks.sliding_window_view(a, WIN)[::HOP][:n]
            for b in range(0, n, batch):
                x = torch.from_numpy(np.ascontiguousarray(view[b : b + batch])).cuda(non_blocking=True)
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    p = torch.sigmoid(model(x)["species"].float())
                idx = (p >= KEEP).nonzero()
                win_l.append((idx[:, 0] + offset + b).cpu().numpy().astype(np.int64))
                cls_l.append(idx[:, 1].cpu().numpy().astype(np.int16))
                prob_l.append(p[idx[:, 0], idx[:, 1]].cpu().numpy().astype(np.float16))
            offset += n
        final = out_dir / name.format(s)
        tmp = final.with_suffix(".tmp.npz")
        np.savez(tmp, keys=np.asarray(keys), n_windows=nwin, dur=dur, ok=ok,
                 win=np.concatenate(win_l) if win_l else np.zeros(0, np.int64),
                 cls=np.concatenate(cls_l) if cls_l else np.zeros(0, np.int16),
                 prob=np.concatenate(prob_l) if prob_l else np.zeros(0, np.float16),
                 hop=HOP_S, win_s=WIN_S, keep=KEEP, ckpt=CKPT)
        os.replace(tmp, final)
        el = time.time() - t0
        print(f"shard {s}: {int(ok.sum())}/{len(keys)} files, {offset} windows ({float(dur.sum()) / 3600:.1f} h), "
              f"{sum(len(c) for c in cls_l)} kept scores, {el:.0f}s ({offset / max(el, 1e-6):.0f} windows/s)", flush=True)


# ============================================================================================ build
def _geo_mask(pairs: pl.DataFrame, strict: bool) -> tuple[np.ndarray, set[str]]:
    """pairs (lat, lon, species) -> keep mask. The XC/iNat pseudolabel rule (xenomae_pseudolabels._geo_allowed:
    iNat geomodel 2.35 polygons, GBIF canonical names), plus ``strict``: species without a range map are dropped."""
    import geopandas as gpd
    import shapely
    from alp_data.discover import GBIFConverter

    sys.path.insert(0, str(Path(__file__).parent))
    from xenomae_pseudolabels import RANGE_MAPS

    need = set(pairs["species"].unique().to_list())
    conv = GBIFConverter()
    geoms: dict[str, list] = {}
    for f in sorted(glob.glob(f"{RANGE_MAPS}/*.gpkg")):
        g = gpd.read_file(f)
        g = g.to_crs("EPSG:4326") if g.crs is not None and str(g.crs) != "EPSG:4326" else g
        for name, geom in zip(g["name"], g.geometry, strict=False):
            try:
                info, ok = conv(name)
            except Exception:  # noqa: BLE001
                ok = False
            gb = info["canonicalName"] if ok else None
            if gb in need and geom is not None:
                geoms.setdefault(gb, []).append(shapely.make_valid(geom))
        del g
    keep = np.ones(len(pairs), dtype=bool)
    lat, lon, sp = pairs["lat"].to_numpy(), pairs["lon"].to_numpy(), pairs["species"].to_numpy()
    has = ~(np.isnan(lat) | np.isnan(lon))
    order = np.argsort(sp, kind="stable")
    bounds = np.flatnonzero(np.r_[True, sp[order][1:] != sp[order][:-1], True])
    for a, b in zip(bounds[:-1], bounds[1:], strict=False):
        rows = order[a:b]
        s = sp[rows[0]]
        if s not in geoms:
            keep[rows] = not strict
            continue
        rows = rows[has[rows]]  # no coordinates: kept
        if len(rows):
            u = shapely.union_all(geoms[s])
            shapely.prepare(u)
            keep[rows] = shapely.contains_xy(u, lon[rows], lat[rows])
    return keep, set(geoms)


def build(src: str, thr: float) -> None:
    sys.path.insert(0, str(Path(__file__).parent))
    from xenomae_pseudolabels import SCHEMA, _events

    d = src_dir(src)
    model_tag = os.environ.get("MODEL_TAG", "xm")
    sdir = d / os.environ.get("SCORES", f"scores_{model_tag}")
    tag = f"{model_tag}_thr{int(round(thr * 100)):03d}"
    strict = os.environ.get("GEO_STRICT", "1") == "1"
    names = json.load(open(sdir / "species.json"))
    if isinstance(names, dict):
        inv = [""] * len(names)
        for k, v in names.items():
            inv[int(v)] = k
        names = inv
    man = pl.read_parquet(d / "manifest.parquet")
    info = {r["key"]: r for r in man.select("key", "site", "lat", "lon", "hour_local", "gcs_path", "duration_s", "rank").iter_rows(named=True)}
    shards = sorted(glob.glob(str(sdir / "scores_[0-9]*.npz")))
    print(f"build {src} {tag}: {len(shards)} shards (strict geo prior: {strict})", flush=True)
    # pass 1: (site, class) pairs seen at >= KEEP -> geo mask per (site, class)
    files = []  # (key, n_windows, dur, win_local, cls, prob) per file, kept scores only
    site_cls = set()
    for f in shards:
        z = np.load(f)
        keys, nwin, dur, ok = z["keys"], z["n_windows"], z["dur"], z["ok"]
        win, cls, prob = z["win"], z["cls"].astype(np.int64), z["prob"].astype(np.float32)
        starts = np.r_[0, np.cumsum(nwin)[:-1]]
        rec = np.searchsorted(starts, win, side="right") - 1
        order = np.argsort(rec, kind="stable")
        rec, win, cls, prob = rec[order], win[order], cls[order], prob[order]
        bnd = np.searchsorted(rec, np.arange(len(keys) + 1))
        for i, k in enumerate(keys):
            if not ok[i]:
                continue
            a, b = bnd[i], bnd[i + 1]
            files.append((str(k), int(nwin[i]), float(dur[i]), win[a:b] - starts[i], cls[a:b], prob[a:b]))
            site_cls.update((info[str(k)]["site"], int(c)) for c in np.unique(cls[a:b]))
    sites = {r["site"]: (r["lat"], r["lon"]) for r in info.values()}
    pairs = pl.DataFrame({"site": [p[0] for p in site_cls], "cls": [p[1] for p in site_cls]})
    pairs = pairs.with_columns(
        pl.col("cls").map_elements(lambda c: names[c], return_dtype=pl.Utf8).alias("species"),
        pl.col("site").map_elements(lambda s: float(sites[s][0] if sites[s][0] is not None else np.nan), return_dtype=pl.Float64).alias("lat"),
        pl.col("site").map_elements(lambda s: float(sites[s][1] if sites[s][1] is not None else np.nan), return_dtype=pl.Float64).alias("lon"),
    )
    keep, with_map = _geo_mask(pairs, strict) if os.environ.get("GEO", "1") == "1" else (np.ones(len(pairs), bool), set())
    allowed = {(s, c) for s, c, k in zip(pairs["site"].to_list(), pairs["cls"].to_list(), keep, strict=False) if k}
    if os.environ.get("SPECIES_ALLOW"):  # optional regional checklist (JSON list of species names), applied after the range maps
        allow = json.load(open(os.path.expanduser(os.environ["SPECIES_ALLOW"])))
        allow = set(allow["species"] if isinstance(allow, dict) else allow)
        allowed = {(s, c) for s, c in allowed if names[c] in allow}
    no_map = sorted({names[c] for c in pairs["cls"].to_list()} - with_map)

    # pass 2: events, statistics, stores
    st = Counter()
    ev_rows: dict[str, list] = {}
    sp_events, sp_hours, sp_sites = Counter(), Counter(), defaultdict(set)
    removed_events, removed_sp = Counter(), Counter()
    site_stats = defaultdict(Counter)
    hour_det = defaultdict(Counter)
    file_rec = {}
    for k, n, du, w, c, p in files:
        site = info[k]["site"]
        st["files"] += 1
        st["hours"] += du / 3600
        st["windows"] += n
        site_stats[site]["hours"] += du / 3600
        okm = np.array([(site, int(x)) in allowed for x in c], dtype=bool) if len(c) else np.zeros(0, bool)
        file_rec[k] = (n, du, w[okm], c[okm], p[okm])
        sel = p >= thr
        st["windows_with_detection_before_geo"] += len(np.unique(w[sel]))
        sel_ok = sel & okm
        st["windows_with_detection"] += len(np.unique(w[sel_ok]))
        hour_det[info[k]["hour_local"]]["windows"] += n
        hour_det[info[k]["hour_local"]]["det_windows"] += len(np.unique(w[sel_ok]))
        evs = []
        for cc in np.unique(c[sel]):
            mm = sel & (c == cc)
            order = np.argsort(w[mm])
            e = _events(w[mm][order], p[mm][order], n, du, thr)
            nm = names[int(cc)]
            if (site, int(cc)) not in allowed:
                removed_events[nm] += len(e)
                removed_sp[nm] += 1
                continue
            evs += [(b, e2, nm, sc) for b, e2, sc in e]
            sp_events[nm] += len(e)
            sp_hours[nm] += int(mm.sum()) * HOP_S / 3600
            sp_sites[nm].add(site)
            site_stats[site]["events"] += len(e)
        if evs:
            ev_rows[k] = sorted(evs)
        st["events"] += len(evs)
    st["events_removed_by_geo"] = sum(removed_events.values())
    st["events_per_hour"] = st["events"] / max(st["hours"], 1e-9)
    st["frac_windows_with_detection"] = st["windows_with_detection"] / max(st["windows"], 1)
    st["species"] = len(sp_events)
    out = {
        "source": src, "threshold": thr, "model_tag": model_tag, "geo_strict": strict, "hop_s": HOP_S, "keep": KEEP,
        **dict(st),
        "top_species_by_events": [(s, n, round(sp_hours[s], 2), len(sp_sites[s])) for s, n in sp_events.most_common(40)],
        "species_all": {s: [n, round(sp_hours[s], 3), len(sp_sites[s])] for s, n in sp_events.most_common()},
        "top_removed_by_geo": removed_events.most_common(40),
        "detected_species_without_range_map": no_map[:200],
        "n_detected_species_without_range_map": len(no_map),
        "per_site": {s: {k2: round(v, 2) for k2, v in c2.items()} for s, c2 in sorted(site_stats.items())},
        "diel_frac_windows_with_detection": {int(h): round(c2["det_windows"] / max(1, c2["windows"]), 4) for h, c2 in sorted(hour_det.items())},
    }
    json.dump(out, open(d / f"stats_{tag}.json", "w"), indent=1)
    print("STATS", json.dumps({k2: v for k2, v in out.items() if k2 != "species_all"}, indent=1), flush=True)

    edir = d / f"events_{tag}"
    edir.mkdir(exist_ok=True)
    for old in glob.glob(f"{edir}/*.parquet"):
        os.remove(old)
    ks = sorted(ev_rows)
    for pi, s0 in enumerate(range(0, len(ks), 20000)):
        kk = ks[s0 : s0 + 20000]
        pl.DataFrame({"key": kk, "begin": [[e[0] for e in ev_rows[k]] for k in kk], "end": [[e[1] for e in ev_rows[k]] for k in kk],
                      "species": [[e[2] for e in ev_rows[k]] for k in kk], "score": [[e[3] for e in ev_rows[k]] for k in kk]},
                     schema=SCHEMA).write_parquet(edir / f"part_{pi:04d}.parquet")

    # training stores, one per dose arm (nested)
    keys_all = sorted(file_rec)
    mm = pl.DataFrame({"key": keys_all, "site": [info[k]["site"] for k in keys_all], "rank": [info[k]["rank"] for k in keys_all],
                       "duration_s": [file_rec[k][1] for k in keys_all]})
    order = _dose_order(mm)
    cum = np.cumsum(mm["duration_s"].to_numpy()[order]) / 3600
    store_cls = sorted({int(c) for k in keys_all for c in np.unique(file_rec[k][3])})
    col_of = {c: i for i, c in enumerate(store_cls)}
    for arm in [a for a in os.environ.get("ARMS", "100,500,all").replace("+", ",").split(",") if a.strip()]:  # "+" also separates (sbatch --export splits on commas)
        n_files = len(order) if arm == "all" else int(np.searchsorted(cum, float(arm))) + 1
        n_files = min(n_files, len(order))
        if arm != "all" and cum[-1] < float(arm) * 0.95:
            print(f"arm {arm} h: only {cum[-1]:.0f} h available, skipped", flush=True)
            continue
        chosen = [keys_all[i] for i in order[:n_files]]
        fidx, t0s, indptr, cl, pr = [], [], [0], [], []
        for fi, k in enumerate(chosen):
            n, du, w, c, p = file_rec[k]
            n10 = int(du // 10)
            for j in range(n10):
                for h in (0, 1):
                    wi = 4 * j + 2 * h  # score window starting at 10 j + 5 h s
                    if wi >= n:
                        break
                    sel = w == wi
                    cl.append(np.array([col_of[int(x)] for x in c[sel]], dtype=np.int32))
                    pr.append(p[sel].astype(np.float16))
                    indptr.append(indptr[-1] + int(sel.sum()))
                if len(indptr) % 2 == 0:  # second half missing (end of file): drop the window
                    indptr.pop()
                    cl.pop()
                    pr.pop()
                    continue
                fidx.append(fi)
                t0s.append(10.0 * j)
        adir = d / f"store_{tag}_{arm if arm == 'all' else 'h%04d' % int(arm)}"
        adir.mkdir(exist_ok=True)
        np.savez(adir / "windows.npz", file_idx=np.asarray(fidx, np.int32), t0=np.asarray(t0s, np.float32),
                 indptr=np.asarray(indptr, np.int64), cls=np.concatenate(cl) if cl else np.zeros(0, np.int32),
                 prob=np.concatenate(pr) if pr else np.zeros(0, np.float16))
        json.dump([info[k]["gcs_path"] for k in chosen], open(adir / "files.json", "w"))
        hrs = sum(file_rec[k][1] for k in chosen) / 3600
        json.dump({"format": "pam_gcs_windows_v1", "species": [names[c] for c in store_cls], "window_s": 10.0, "half_s": 5.0,
                   "sr": SR, "source": src, "threshold": thr, "model_tag": model_tag, "geo_strict": strict, "keep": KEEP,
                   "files": len(chosen), "hours": hrs, "windows": len(fidx), "sites": sorted({info[k]["site"] for k in chosen}),
                   "checkpoint": CKPT or "see scores species.json", "built": time.strftime("%Y-%m-%d %H:%M")},
                  open(adir / "meta.json", "w"), indent=1)
        print(f"store {adir.name}: {len(chosen)} files, {hrs:.1f} h, {len(fidx)} windows of 10 s, {len(store_cls)} classes", flush=True)


# ============================================================================================ calibration
def calib() -> None:
    """XenoMAE threshold matching BirdCODE@0.40 window precision on POW-test_5s + Dartmouth dev (both protocols of
    birdcode_eval_endpoints.calibrate: classes of each set's vocabulary / all classes BirdCODE covers)."""
    import torch

    cache = Path(os.path.expanduser(os.environ.get("AVEX_EVAL_CACHE", "~/esp-data-dev/perch2/eval_cache")))
    bcdir = Path(os.environ["BC_SCORES"])
    target = json.load(open(os.path.expanduser("~/esp-data-dev/perch2/birdcode_eval/endpoints.json")))["calibration"]["birdcode"]["0.4"]
    model, names = _load_xenomae()
    if isinstance(names, dict):
        species_map = dict(names)
    else:
        species_map = {n: i for i, n in enumerate(names)}
    n_species = len(species_map)
    bc_classes = json.load(open(bcdir / "classes.json"))
    covered = np.zeros(n_species, bool)
    for c in bc_classes:
        if c in species_map:
            covered[species_map[c]] = True
    pow_file = json.load(open("configs/data_configs/perch2/fastmode_pow_species.json"))
    labels = {k: json.load(open(cache / f"{n}_32000_160000.json")) for k, n in (("pow", "pow_test5s"), ("dart", "dartmouth_dev"))}

    def multihot(labs: list, index: dict) -> tuple[np.ndarray, np.ndarray]:  # = birdcode_eval_endpoints.multihot
        y = np.zeros((len(labs), n_species), np.float32)
        ok = np.zeros(len(labs), bool)
        for i, lab in enumerate(labs):
            if lab is None:
                continue
            ok[i] = True
            for c in lab:
                if c in index:
                    y[i, index[c]] = 1.0
        return y, ok

    code_index = {c: species_map[n] for c, n in pow_file["ebird_to_canonical"].items() if n in species_map}
    truth = {"pow": multihot(labels["pow"], code_index), "dart": multihot(labels["dart"], species_map)}
    man = json.load(open("configs/data_configs/perch2/dartmouth_eval_manifest.json"))
    vocab = {"pow": np.array(sorted(code_index.values())), "dart": np.array(sorted(species_map[s] for s in man["species"] if s in species_map))}
    probs = {}
    for k, n in (("pow", "pow_test5s"), ("dart", "dartmouth_dev")):
        w = np.load(cache / f"{n}_32000_160000.npy", mmap_mode="r")
        outs = []
        for s in range(0, len(w), 256):
            x = torch.from_numpy(np.ascontiguousarray(w[s : s + 256])).float().div(32767.0).cuda()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                outs.append(torch.sigmoid(model(x)["species"].float()).cpu().numpy())
        probs[k] = np.concatenate(outs)

    def pr(thr: float, restrict: bool) -> dict:
        tp = fp = npos = 0
        for k in probs:
            y, ok = truth[k]
            cols = vocab[k] if restrict else np.flatnonzero(covered)
            cols = cols[covered[cols]]
            p = probs[k][ok][:, cols]
            t = y[ok][:, cols] > 0
            hit = p >= thr
            tp += int((hit & t).sum())
            fp += int((hit & ~t).sum())
            npos += int(t.sum())
        return {"precision": tp / max(1, tp + fp), "recall": tp / max(1, npos), "detections": tp + fp}

    res = {"checkpoint": CKPT, "birdcode_0.40": target}
    for mode in ("in_vocab", "all_classes"):
        curve = [(round(t, 2), pr(t, mode == "in_vocab")) for t in np.arange(0.05, 0.99, 0.01)]
        match = next(((t, m2) for t, m2 in curve if m2["precision"] >= target[mode]["precision"]), curve[-1])
        res[mode] = {"threshold": match[0], **match[1], "curve": {str(t): m2 for t, m2 in curve[::5]}}
        print(f"calib {mode}: BirdCODE@0.40 {target[mode]} -> threshold {match[0]} {match[1]}", flush=True)
    run = Path(CKPT).parent.name
    json.dump(res, open(ROOT / f"calibration_{run}_{Path(CKPT).stem}.json", "w"), indent=1)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "manifest":
        manifest(sys.argv[2])
    elif cmd == "download":
        download(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    elif cmd == "register":
        register(sys.argv[2])
    elif cmd == "ingest_manifest":
        ingest_manifest(sys.argv[2])
    elif cmd == "infer":
        infer(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    elif cmd == "build":
        for t in sys.argv[3:]:
            build(sys.argv[2], float(t))
    elif cmd == "calib":
        calib()
    else:
        raise SystemExit(__doc__)
