# ruff: noqa: DOC201
"""Shared helpers for the repertoire validation-set builders."""

from __future__ import annotations

import collections
import csv
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

TARGET_SR = 32000
FIELDS = ["clip_id", "path", "call_type", "individual", "group", "duration_s", "orig_sr", "source_file"]


def to_mono_32k(x: np.ndarray, sr: int) -> np.ndarray:
    """Float waveform in [-1, 1] (1-D) -> float32 at 32 kHz (soxr VHQ), no padding."""
    x = np.asarray(x, dtype=np.float64)
    if sr != TARGET_SR:
        x = soxr.resample(x, sr, TARGET_SR, quality="VHQ")
    return x.astype(np.float32)


def write_wav16(path: Path, y: np.ndarray) -> int:
    """Write 16-bit PCM mono at 32 kHz; returns the number of samples that had to be clipped."""
    n_over = int(np.sum(np.abs(y) > 32767 / 32768))
    pcm = np.clip(np.round(y * 32768.0), -32768, 32767).astype(np.int16)
    sf.write(str(path), pcm, TARGET_SR, subtype="PCM_16")
    return n_over


def write_manifest(path: Path, rows: list[dict], fields: list[str] = FIELDS) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def count_table(rows: list[dict]) -> str:
    """Markdown table: clips, distinct groups and distinct individuals per call type."""
    n = collections.Counter(r["call_type"] for r in rows)
    g = collections.defaultdict(set)
    ind = collections.defaultdict(set)
    for r in rows:
        g[r["call_type"]].add(r["group"])
        if r["individual"]:
            ind[r["call_type"]].add(r["individual"])
    lines = ["| call_type | clips | groups | individuals |", "|---|---:|---:|---:|"]
    for k, v in sorted(n.items(), key=lambda kv: -kv[1]):
        lines.append(f"| {k} | {v} | {len(g[k])} | {len(ind[k])} |")
    all_g = {r["group"] for r in rows}
    all_i = {r["individual"] for r in rows if r["individual"]}
    lines.append(f"| **total** | {len(rows)} | {len(all_g)} | {len(all_i)} |")
    return "\n".join(lines)


def duration_summary(rows: list[dict]) -> str:
    d = np.array([float(r["duration_s"]) for r in rows])
    q = np.percentile(d, [0, 5, 50, 95, 100])
    return (
        f"duration_s min/p5/median/p95/max = {q[0]:.3f}/{q[1]:.3f}/{q[2]:.3f}/{q[3]:.3f}/{q[4]:.3f}; "
        f"total {d.sum() / 60:.1f} min; clips < 50 ms: {int((d < 0.05).sum())}; clips < 100 ms: {int((d < 0.1).sum())}"
    )
