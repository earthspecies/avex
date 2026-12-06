"""Opt-in per-phase timing and profiling of training steps (benchmarking only; everything is off by default).

Environment variables read by :class:`avex.training.train.Trainer`:

* ``AVEX_STEP_TIMING=1``     - CUDA-event timing of each phase of every training step (H2D copy, forward
                               incl. mixup and losses, backward, optimiser step) plus the CPU time spent
                               issuing each phase; logged as ``[PHASES]`` lines every ``log_steps`` steps.
* ``AVEX_PROFILE=S:N:DIR``   - run ``torch.profiler`` over training steps S .. S+N-1 and write
                               ``DIR/profile_rank<r>.txt`` (op table sorted by CUDA time, plus the time inside
                               each ``record_function`` range) and ``DIR/trace_rank<r>.json`` (Chrome trace).
* ``AVEX_STOP_AFTER=K``      - end the process after K training steps (no checkpoint is written).
* ``AVEX_DUMP_BATCH=PATH``   - save the first training batch (as given to the strategy, on the CPU) to PATH.

``rf(name)`` wraps a block in a profiler range when profiling is active and is a no-op otherwise.
"""

from __future__ import annotations

import contextlib
import logging
import os
import time
from typing import Any, Dict, List, Optional

import torch

logger = logging.getLogger(__name__)

_ACTIVE = False


def rf(name: str) -> contextlib.AbstractContextManager:
    """Profiler range ``name`` while profiling is active, otherwise a no-op context.

    Returns
    -------
    contextlib.AbstractContextManager
        The context manager.
    """
    if _ACTIVE:
        return torch.profiler.record_function(name)
    return contextlib.nullcontext()


class StepTimer:
    """Per-phase GPU (CUDA events) and CPU timing of training steps."""

    PHASES = ("h2d", "forward", "backward", "optimizer")

    def __init__(self, device: torch.device) -> None:
        self.enabled = os.environ.get("AVEX_STEP_TIMING", "0") == "1" and device.type == "cuda"
        self.stop_after = int(os.environ.get("AVEX_STOP_AFTER", "0") or 0)
        self.dump_path = os.environ.get("AVEX_DUMP_BATCH") or None
        prof = os.environ.get("AVEX_PROFILE", "")
        self.prof_start = self.prof_n = 0
        self.prof_dir: Optional[str] = None
        if prof:
            s, n, d = prof.split(":", 2)
            self.prof_start, self.prof_n, self.prof_dir = int(s), int(n), d
        self._prof = None
        self._pending: List[List[torch.cuda.Event]] = []
        self._cpu: Dict[str, float] = {p: 0.0 for p in self.PHASES}
        self._gpu: Dict[str, float] = {p: 0.0 for p in self.PHASES}
        self._gpu_step = 0.0
        self._n = 0
        self._events: List[torch.cuda.Event] = []
        self._t_cpu = 0.0

    # ---------------- per step ---------------- #
    def step_begin(self, step: int) -> None:
        global _ACTIVE
        if self.prof_dir and step == self.prof_start and self._prof is None:
            os.makedirs(self.prof_dir, exist_ok=True)
            self._prof = torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                record_shapes=False,
                with_stack=False,
            )
            self._prof.__enter__()
            _ACTIVE = True
        if self.enabled:
            self._events = [torch.cuda.Event(enable_timing=True)]
            self._events[0].record()
            self._t_cpu = time.perf_counter()

    def mark(self, phase: str) -> None:
        """End of ``phase`` (one of PHASES, in order)."""
        if not self.enabled:
            return
        ev = torch.cuda.Event(enable_timing=True)
        ev.record()
        self._events.append(ev)
        now = time.perf_counter()
        self._cpu[phase] += now - self._t_cpu
        self._t_cpu = now

    def step_end(self, step: int) -> None:
        global _ACTIVE
        if self.enabled and len(self._events) == len(self.PHASES) + 1:
            self._pending.append(self._events)
            self._n += 1
        if self._prof is not None and step == self.prof_start + self.prof_n - 1:
            torch.cuda.synchronize()
            self._prof.__exit__(None, None, None)
            _ACTIVE = False
            self._write_profile()
            self._prof = None

    def maybe_stop(self, step: int) -> None:
        if self.stop_after and step >= self.stop_after:
            logger.info("[STEP_TIMING] AVEX_STOP_AFTER=%d reached; ending the process", self.stop_after)
            for h in logging.getLogger().handlers:
                h.flush()
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                torch.distributed.barrier()
            os._exit(0)

    def dump(self, batch: Dict[str, Any]) -> None:
        if not self.dump_path:
            return
        out = {}
        for k, v in batch.items():
            out[k] = v.detach().cpu() if isinstance(v, torch.Tensor) else v
        torch.save(out, self.dump_path)
        logger.info("[STEP_TIMING] first batch saved to %s", self.dump_path)
        self.dump_path = None

    # ---------------- reporting ---------------- #
    def report(self) -> Optional[str]:
        if not self.enabled or not self._n:
            return None
        torch.cuda.synchronize()
        for evs in self._pending:
            for i, p in enumerate(self.PHASES):
                self._gpu[p] += evs[i].elapsed_time(evs[i + 1])
            self._gpu_step += evs[0].elapsed_time(evs[-1])
        n = self._n
        msg = "[PHASES] GPU ms/step: " + " ".join(f"{p}={self._gpu[p] / n:.1f}" for p in self.PHASES)
        msg += f" (sum {self._gpu_step / n:.1f})"
        msg += " | CPU issue ms/step: " + " ".join(f"{p}={1e3 * self._cpu[p] / n:.1f}" for p in self.PHASES)
        self._pending = []
        self._cpu = {p: 0.0 for p in self.PHASES}
        self._gpu = {p: 0.0 for p in self.PHASES}
        self._gpu_step = 0.0
        self._n = 0
        return msg

    def _write_profile(self) -> None:
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        prof = self._prof
        path = os.path.join(self.prof_dir, f"profile_rank{rank}.txt")
        ka = prof.key_averages()
        with open(path, "w") as f:
            f.write(f"steps {self.prof_start}..{self.prof_start + self.prof_n - 1} ({self.prof_n} steps)\n\n")
            f.write("== record_function ranges (CPU total = wall time of the range on the host)\n")
            rows = [e for e in ka if e.key.startswith("ph:")]
            for e in sorted(rows, key=lambda e: e.key):
                dev_t = getattr(e, "device_time_total", getattr(e, "cuda_time_total", 0.0))
                f.write(
                    f"{e.key:40s} calls={e.count:5d} cpu_total={e.cpu_time_total / 1e3 / self.prof_n:9.2f} ms/step "
                    f"device_total={dev_t / 1e3 / self.prof_n:9.2f} ms/step\n"
                )
            f.write("\n== ops by device time\n")
            try:
                f.write(ka.table(sort_by="self_device_time_total", row_limit=80, max_name_column_width=90))
            except Exception:  # noqa: BLE001
                f.write(ka.table(sort_by="self_cuda_time_total", row_limit=80, max_name_column_width=90))
        try:
            prof.export_chrome_trace(os.path.join(self.prof_dir, f"trace_rank{rank}.json"))
        except Exception as exc:  # noqa: BLE001
            logger.warning("chrome trace export failed: %s", exc)
        logger.info("[STEP_TIMING] profile written to %s", path)
