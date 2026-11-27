"""Run the `avex` CLI with onnxruntime's CPU thread pool pinned to the Slurm allocation.

avex/models/perch2.py builds its InferenceSession with default options; on the Slurm nodes
onnxruntime then sizes its pool from the whole machine (48 threads) inside a 16-CPU cgroup
(pthread_setaffinity_np errors, ~7 s per batch of 32). This wrapper only injects
SessionOptions(intra_op_num_threads=N); model, weights and outputs are unchanged.

Usage: python jobs/perch2_avex_launcher.py evaluate --config ... (same args as `avex`).
"""

import os
import sys

import onnxruntime as ort

_n = int(os.environ.get("PERCH2_ORT_THREADS") or os.environ.get("SLURM_CPUS_PER_GPU") or len(os.sched_getaffinity(0)))
_Orig = ort.InferenceSession


def _session(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
    if kwargs.get("sess_options") is None:
        so = ort.SessionOptions()
        so.intra_op_num_threads = _n
        so.inter_op_num_threads = 1
        kwargs["sess_options"] = so
    print(f"[perch2_avex_launcher] onnxruntime InferenceSession with intra_op_num_threads={_n}", flush=True)
    return _Orig(*args, **kwargs)


ort.InferenceSession = _session

from avex.cli import cli  # noqa: E402

if __name__ == "__main__":
    sys.argv[0] = "avex"
    cli()
