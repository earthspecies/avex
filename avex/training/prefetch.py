"""Background host->GPU prefetch of training batches (opt-in: ``audio_config.extra_config.gpu_prefetch: true``).

Without it, ``batch_to_torch`` copies each batch to the GPU from pageable NumPy memory on the training
thread. Such a copy is synchronous: the host first waits for the GPU to finish the previous step, then
the GPU idles while the ~80 MB waveform is staged (measured: ~25 ms of GPU time and ~55 ms of host time
per step at batch 256).

``DevicePrefetcher`` wraps the DataLoader. A background thread takes batch i+1 while step i runs,
copies its arrays into pinned host memory and issues the copies on a side CUDA stream. The training
thread makes its stream wait for that copy (a GPU-side wait, not a host sync). Batch contents and
order are unchanged; the int16 -> float conversion still happens in ``batch_to_torch``.
"""

from __future__ import annotations

import logging
import queue
import threading
from typing import Any, Dict, Iterator, List, Tuple

import numpy as np
import torch

logger = logging.getLogger(__name__)

_END = object()


class DevicePrefetcher:
    """Iterate a DataLoader with batches already on ``device`` (copied on a side stream, ``depth`` ahead)."""

    def __init__(self, loader: Any, device: torch.device, depth: int = 2) -> None:  # noqa: ANN401
        self.loader = loader
        self.device = device
        self.depth = max(1, int(depth))
        self.sampler = getattr(loader, "sampler", None)
        self.dataset = getattr(loader, "dataset", None)

    def __len__(self) -> int:
        return len(self.loader)

    def _convert(self, batch: Dict[str, Any], stream: torch.cuda.Stream) -> Tuple[Dict[str, Any], List[torch.Tensor]]:
        out: Dict[str, Any] = {}
        moved: List[torch.Tensor] = []
        with torch.cuda.stream(stream):
            for key, value in batch.items():
                if hasattr(value, "load") and not isinstance(value, (np.ndarray, torch.Tensor)):
                    value = value.load()  # a file-transport handle the pin thread did not read
                t = None
                if isinstance(value, np.ndarray):
                    try:
                        t = torch.from_numpy(np.ascontiguousarray(value))
                    except TypeError:  # e.g. object / string arrays: leave as they are
                        t = None
                elif isinstance(value, torch.Tensor):
                    t = value
                if t is None or t.device.type != "cpu":
                    out[key] = value if t is None else t
                    continue
                if not t.is_pinned():
                    pinned = torch.empty(t.shape, dtype=t.dtype, pin_memory=True)
                    pinned.copy_(t)
                    t = pinned
                d = t.to(self.device, non_blocking=True)
                moved.append(d)
                out[key] = d
        return out, moved

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        q: "queue.Queue[Any]" = queue.Queue(maxsize=self.depth)
        stop = threading.Event()
        device = self.device

        def worker() -> None:
            try:
                torch.cuda.set_device(device)
                stream = torch.cuda.Stream(device=device)
                for batch in self.loader:
                    if stop.is_set():
                        break
                    out, moved = self._convert(batch, stream)
                    ev = torch.cuda.Event()
                    ev.record(stream)
                    q.put((out, moved, ev))
            except BaseException as exc:  # noqa: BLE001 - re-raised on the training thread
                q.put(exc)
                return
            q.put(_END)

        th = threading.Thread(target=worker, name="avex-gpu-prefetch", daemon=True)
        th.start()
        try:
            while True:
                item = q.get()
                if item is _END:
                    break
                if isinstance(item, BaseException):
                    raise item
                out, moved, ev = item
                cur = torch.cuda.current_stream(device)
                cur.wait_event(ev)
                for t in moved:
                    t.record_stream(cur)  # memory allocated on the side stream, used on this one
                yield out
        finally:
            stop.set()
            # drain so the worker can exit if it is blocked on a full queue
            while th.is_alive():
                try:
                    q.get(timeout=0.1)
                except queue.Empty:
                    pass
