"""Extract a .rar without root: try system tools, then libarchive (system .so via libarchive-c), then a
pip-installed bundled 7-Zip (`py7zz`). Returns the name of the backend that worked."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path


def _run(cmd: list[str], cwd: Path) -> bool:
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)  # noqa: S603
    if r.returncode != 0:
        print(f"RAR backend failed: {' '.join(cmd[:2])} rc={r.returncode} {r.stderr.strip()[-300:]}")
    return r.returncode == 0


def _has_files(d: Path) -> bool:
    return any(p.is_file() for p in d.rglob("*"))


def extract_rar(rar: Path, dest: Path) -> str:
    rar, dest = rar.resolve(), dest.resolve()
    tools = {t: shutil.which(t) for t in ("unrar", "7z", "7zz", "7za", "unar", "bsdtar")}
    print(f"RAR system tools: {tools}")
    attempts = []
    if tools["unrar"]:
        attempts.append(("unrar", ["unrar", "x", "-o+", "-y", str(rar)]))
    for t in ("7z", "7zz"):
        if tools[t]:
            attempts.append((t, [t, "x", "-y", str(rar)]))
    if tools["unar"]:
        attempts.append(("unar", ["unar", "-f", str(rar)]))
    if tools["bsdtar"]:
        attempts.append(("bsdtar", ["bsdtar", "-xf", str(rar)]))
    for name, cmd in attempts:
        shutil.rmtree(dest, ignore_errors=True)
        dest.mkdir(parents=True)
        if _run(cmd, dest) and _has_files(dest):
            return name
    # libarchive-c (needs a system libarchive.so)
    shutil.rmtree(dest, ignore_errors=True)
    dest.mkdir(parents=True)
    try:
        import libarchive

        cwd = os.getcwd()
        os.chdir(dest)
        try:
            libarchive.extract_file(str(rar))
        finally:
            os.chdir(cwd)
        if _has_files(dest):
            return f"libarchive-c ({libarchive.ffi.version_number()})"
    except Exception as e:  # noqa: BLE001
        print(f"RAR backend failed: libarchive-c {e!r}"[:400])
    # bundled 7-Zip from PyPI
    shutil.rmtree(dest, ignore_errors=True)
    dest.mkdir(parents=True)
    try:
        import py7zz

        binary = py7zz.find_7z_binary() if hasattr(py7zz, "find_7z_binary") else None
        if binary is None:
            from py7zz import core

            binary = core.find_7z_binary()
        if _run([str(binary), "x", "-y", str(rar)], dest) and _has_files(dest):
            return f"py7zz bundled 7zz ({binary})"
    except Exception as e:  # noqa: BLE001
        print(f"RAR backend failed: py7zz {e!r}"[:400])
    raise RuntimeError(f"no working RAR extractor for {rar.name}")


if __name__ == "__main__":
    print(extract_rar(Path(sys.argv[1]), Path(sys.argv[2])))
