# ruff: noqa: E501
"""Copy a local tree of FLACs to GCS as-is (resumable, sharded), and verify it.

  upload <local root> <gs prefix> <worker> <workers> <record dir>
      every top-level subdirectory d with crc32(d) % workers == worker; each file <d>/<name> is uploaded unchanged
      to <gs prefix>/<d>/<name> unless an object of the same size exists (listing of the prefix, one per worker).
      Writes <record dir>/upload_<worker>.csv (rel, bytes, status).
  verify <local root> <gs prefix> <record dir> [n_sample]
      lists the GCS prefix, compares names/sizes with the local tree; decodes n_sample random objects from GCS and
      checks sample rate, channels, frames and md5 against the local file. Writes <record dir>/verify.json.
"""

import hashlib
import io
import json
import os
import random
import sys
import threading
import time
import urllib.parse
import zlib
from concurrent.futures import ThreadPoolExecutor

import requests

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


def split(gs: str) -> tuple[str, str]:
    b, _, o = gs[5:].partition("/")
    return b, o


def list_prefix(gs: str) -> dict[str, int]:
    b, p = split(gs.rstrip("/") + "/")
    out, tokn = {}, None
    while True:
        params = {"prefix": p, "fields": "items(name,size),nextPageToken", "maxResults": 1000}
        if tokn:
            params["pageToken"] = tokn
        r = sess().get(f"https://storage.googleapis.com/storage/v1/b/{b}/o", params=params,
                       headers={"Authorization": f"Bearer {token()}"}, timeout=120)
        r.raise_for_status()
        j = r.json()
        for it in j.get("items", []):
            out[it["name"][len(p):]] = int(it["size"])
        tokn = j.get("nextPageToken")
        if not tokn:
            return out


def upload(path: str, gs: str) -> None:
    b, o = split(gs)
    data = open(path, "rb").read()
    for attempt in range(6):
        try:
            r = sess().post(f"https://storage.googleapis.com/upload/storage/v1/b/{b}/o",
                            params={"uploadType": "media", "name": o, "ifGenerationMatch": "0"}, data=data,
                            headers={"Authorization": f"Bearer {token()}", "Content-Type": "audio/flac"}, timeout=300)
            if r.status_code == 412:  # exists already (written concurrently / earlier): fine
                return
            r.raise_for_status()
            return
        except Exception:  # noqa: BLE001
            if attempt == 5:
                raise
            time.sleep(2 ** attempt)


def local_files(root: str, worker: int | None = None, workers: int = 1) -> list[tuple[str, int]]:
    out = []
    for d in sorted(os.scandir(root), key=lambda e: e.name):
        if not d.is_dir() or (worker is not None and zlib.crc32(d.name.encode()) % workers != worker):
            continue
        for f in os.scandir(d.path):
            if f.is_file() and f.name.endswith(".flac"):
                out.append((f"{d.name}/{f.name}", f.stat().st_size))
    return out


def cmd_upload(root: str, gs: str, worker: int, workers: int, rec: str) -> None:
    t0 = time.time()
    files = local_files(root, worker, workers)
    have = list_prefix(gs)
    todo = [(r, s) for r, s in files if have.get(r) != s]
    print(f"worker {worker}/{workers}: {len(files)} local files ({sum(s for _, s in files) / 1e9:.2f} GB), {len(todo)} to upload", flush=True)
    status = {r: "present" for r, s in files if have.get(r) == s}

    def one(item: tuple[str, int]) -> tuple[str, str]:
        r, _ = item
        try:
            upload(os.path.join(root, r), f"{gs.rstrip('/')}/{r}")
            return r, "uploaded"
        except Exception as exc:  # noqa: BLE001
            return r, f"error {type(exc).__name__}: {str(exc)[:120]}"

    with ThreadPoolExecutor(int(os.environ.get("THREADS", "16"))) as ex:
        for i, (r, st) in enumerate(ex.map(one, todo)):
            status[r] = st
            if i % 2000 == 0:
                print(f"  {i}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)
    os.makedirs(rec, exist_ok=True)
    with open(f"{rec}/upload_{worker}.csv", "w") as fh:
        fh.write("rel,bytes,status\n")
        for r, s in files:
            fh.write(f"{r},{s},{status.get(r, 'missing')}\n")
    err = sum(1 for v in status.values() if v.startswith("error"))
    print(f"UPLOAD_WORKER_DONE {worker}: {len(files)} files, errors {err}, {time.time() - t0:.0f}s", flush=True)


def cmd_verify(root: str, gs: str, rec: str, n: int) -> None:
    import soundfile as sf

    loc = dict(local_files(root))
    remote = list_prefix(gs)
    missing = sorted(set(loc) - set(remote))
    size_mismatch = sorted(r for r in loc if r in remote and remote[r] != loc[r])
    extra = sorted(set(remote) - set(loc))
    rng = random.Random(0)
    checks = []
    for r in rng.sample(sorted(set(loc) & set(remote)), min(n, len(loc))):
        b, o = split(f"{gs.rstrip('/')}/{r}")
        data = sess().get(f"https://storage.googleapis.com/{b}/{urllib.parse.quote(o, safe='/')}",
                          headers={"Authorization": f"Bearer {token()}"}, timeout=120).content
        a, sr = sf.read(io.BytesIO(data), dtype="int16", always_2d=True)
        la, lsr = sf.read(os.path.join(root, r), dtype="int16", always_2d=True)
        checks.append({"rel": r, "sr": sr, "channels": a.shape[1], "seconds": round(a.shape[0] / sr, 3),
                       "md5_equal": hashlib.md5(data).hexdigest() == hashlib.md5(open(os.path.join(root, r), "rb").read()).hexdigest(),
                       "samples_equal": bool(a.shape == la.shape and (a == la).all() and sr == lsr)})
    res = {"local_files": len(loc), "local_gb": sum(loc.values()) / 1e9, "local_dirs": len({r.split('/')[0] for r in loc}),
           "remote_files": len(remote), "missing": len(missing), "missing_examples": missing[:10], "size_mismatch": len(size_mismatch),
           "extra_remote": len(extra), "sample": checks, "sample_all_ok": all(c["md5_equal"] and c["samples_equal"] for c in checks)}
    json.dump(res, open(f"{rec}/verify.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "sample"}, indent=1))
    for c in checks:
        print("VERIFY", c)
    print("VERIFY_DONE")


if __name__ == "__main__":
    if sys.argv[1] == "upload":
        cmd_upload(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), sys.argv[6])
    else:
        cmd_verify(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]) if len(sys.argv) > 5 else 20)
