# ruff: noqa: E501
"""S2L (NASA ORNL DAAC Acoustic_Data_SonomaCounty_CA_2341) access check, run on a compute node.

1. earthaccess login from the existing ~/.netrc (never printed or copied); fetch one granule; report header (format, SR).
2. Throughput at 1/4/16/32 concurrent downloads (MB/s, files/min, HTTP status counts incl. 429/503/401).
3. Collection metadata: DOI, citation, use constraints / licence.
Usage: python pam_s2l_access_check.py <nasa_s2l.parquet> [levels, default 1,4,16,32] [files per level, default 48]
"""
import json
import struct
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import earthaccess
import polars as pl

auth = earthaccess.login(strategy="netrc", persist=False)
print("AUTH authenticated:", bool(getattr(auth, "authenticated", False)), flush=True)
df = pl.read_parquet(sys.argv[1]).sample(n=2000, seed=1)
links = df["data_link"].to_list()
levels = [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "1,4,16,32").split(",")]
per = int(sys.argv[3]) if len(sys.argv) > 3 else 48
local = threading.local()


def sess():
    s = getattr(local, "s", None)
    if s is None:
        s = local.s = earthaccess.get_requests_https_session()
    return s


r = sess().get(links[0], timeout=120)
print("ONE status", r.status_code, "bytes", len(r.content), flush=True)
h = r.content
if h[:4] == b"RIFF":
    pos = 12
    while pos + 8 <= len(h):
        c, n = h[pos:pos + 4], struct.unpack("<I", h[pos + 4:pos + 8])[0]
        if c == b"fmt ":
            tag, ch, sr, _, _, bits = struct.unpack("<HHIIHH", h[pos + 8:pos + 24])
            print(f"FORMAT WAV tag={tag} channels={ch} sr={sr} bits={bits}", flush=True)
        if c == b"data":
            print("DATA bytes", n, "seconds", n / (sr * ch * bits // 8), flush=True)
            break
        pos += 8 + n + (n & 1)
else:
    print("FORMAT not RIFF:", h[:4], flush=True)
rr = sess().get(links[1], headers={"Range": "bytes=0-65535"}, timeout=120)
print("RANGE status", rr.status_code, "bytes", len(rr.content), flush=True)

off = 2
for lv in levels:
    batch = links[off:off + max(per, lv * 3)]
    off += len(batch)
    codes = Counter()
    nbytes = [0]
    lock = threading.Lock()

    def get(u):
        t = time.time()
        try:
            x = sess().get(u, timeout=300)
            with lock:
                codes[x.status_code] += 1
                if x.status_code == 200:
                    nbytes[0] += len(x.content)
        except Exception as e:  # noqa: BLE001
            with lock:
                codes[type(e).__name__] += 1
        return time.time() - t

    t0 = time.time()
    with ThreadPoolExecutor(lv) as ex:
        lat = list(ex.map(get, batch))
    el = time.time() - t0
    print(f"LEVEL {lv}: {len(batch)} files in {el:.1f}s -> {nbytes[0] / 1e6 / el:.1f} MB/s, {len(batch) / el * 60:.0f} files/min, "
          f"median latency {sorted(lat)[len(lat) // 2]:.2f}s, status {dict(codes)}", flush=True)
    time.sleep(5)

for c in earthaccess.search_datasets(short_name="Acoustic_Data_SonomaCounty_CA_2341"):
    u = c["umm"]
    print("COLLECTION", u.get("ShortName"), u.get("Version"), json.dumps(u.get("DOI")), flush=True)
    for k in ("UseConstraints", "AccessConstraints", "CollectionCitations", "TemporalExtents", "RelatedUrls"):
        print(k, json.dumps(u.get(k))[:1500], flush=True)
