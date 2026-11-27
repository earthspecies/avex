"""Open a large remote zip with HTTP range requests (no full download).

Edmond (Dataverse) answers `GET /api/access/datafile/<id>` with a redirect to a pre-signed S3
URL; HEAD is refused, range GET works. `RangeFile` resolves the redirect, issues range GETs with
a read-ahead buffer and re-resolves the redirect when the signed URL expires.
"""

from __future__ import annotations

import io
import time
import zipfile

import requests


class RangeFile(io.RawIOBase):
    """Read-only seekable file over HTTP range requests."""

    def __init__(self, url: str, chunk: int = 8 << 20) -> None:
        self.url = url
        self.chunk = chunk
        self.session = requests.Session()
        self.session.headers["User-Agent"] = "python-requests (dataset ingest)"
        self._signed: str | None = None
        self._pos = 0
        self._buf_start = 0
        self._buf = b""
        self.n_requests = 0
        self.n_bytes = 0
        self.size = self._probe_size()

    def _resolve(self) -> str:
        r = self.session.get(self.url, headers={"Range": "bytes=0-0"}, allow_redirects=False, timeout=60)
        if r.status_code in (301, 302, 303, 307, 308):
            self._signed = r.headers["Location"]
        else:  # served directly
            self._signed = self.url
        r.close()
        return self._signed

    def _get(self, start: int, end: int) -> requests.Response:
        last = None
        for attempt in range(6):
            try:
                url = self._signed or self._resolve()
                r = self.session.get(url, headers={"Range": f"bytes={start}-{end}"}, timeout=300)
                if r.status_code == 206:
                    self.n_requests += 1
                    self.n_bytes += len(r.content)
                    return r
                last = f"HTTP {r.status_code}"
                self._signed = None  # expired signature etc.
            except requests.RequestException as e:  # noqa: PERF203
                last = repr(e)
                self._signed = None
            time.sleep(2 * (attempt + 1))
        raise OSError(f"range GET {start}-{end} failed: {last}")

    def _probe_size(self) -> int:
        r = self._get(0, 0)
        return int(r.headers["Content-Range"].split("/")[1])

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = 0) -> int:
        if whence == 0:
            self._pos = offset
        elif whence == 1:
            self._pos += offset
        else:
            self._pos = self.size + offset
        return self._pos

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            n = self.size - self._pos
        n = min(n, self.size - self._pos)
        if n <= 0:
            return b""
        off = self._pos - self._buf_start
        if not (0 <= off and off + n <= len(self._buf)):
            end = min(self.size, self._pos + max(n, self.chunk)) - 1
            self._buf = self._get(self._pos, end).content
            self._buf_start = self._pos
            off = 0
        out = self._buf[off : off + n]
        self._pos += len(out)
        return out

    def readinto(self, b) -> int:  # noqa: ANN001
        data = self.read(len(b))
        b[: len(data)] = data
        return len(data)


def open_remote_zip(url: str) -> tuple[zipfile.ZipFile, RangeFile]:
    rf = RangeFile(url)
    return zipfile.ZipFile(rf), rf
