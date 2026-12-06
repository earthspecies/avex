# CLAUDE.md

## This dev VM is small: 14 GB RAM, 4 CPUs, no swap

On 2026-11-26 a local data-conversion script (28M rows held in Python lists) used all the RAM
and crashed the VM. Treat the VM as an editor and a job launcher, not a compute box.

**Hard limits for anything run locally on the VM**

- Never run data processing, model code, or anything that loads a dataset or a large file here.
  Submit it to Slurm (`--partition=cpu` for CPU work; see `jobs/perch2/*.sh` for templates).
- Every local command that is not a trivial file/git/text operation must be memory-capped:
  `systemd-run --user --scope -q -p MemoryMax=2G -p MemorySwapMax=0 <cmd>`, or
  `( ulimit -v 2000000; <cmd> )` if systemd-run is unavailable. Budget: 2 GB per process,
  4 GB in total across everything Claude starts, at most 2 background processes at once.
- No local Python that accumulates rows in memory. Small scripts only: parsing a log,
  aggregating a results CSV, a unit check on a few values.
- No recursive `grep`/`find`/`du` over `/mnt/home`, `/mnt/home/logs` (very large) or dataset
  trees; target specific files or directories and wrap with `timeout`.
- Do not start processes with `nohup ... &` inside a tool call; use the background-task
  mechanism so they are tracked and can be stopped.
- Before launching anything non-trivial locally, check `free -g`; stop if available memory is
  under 4 GB.

**On Slurm**

- Request memory explicitly (`--mem`) and size it from the data: holding N rows of Python
  objects costs roughly 100+ bytes per value. Prefer streaming/chunked writes (e.g. one
  parquet part per input shard) over building one big in-memory table.
- `ssh slurm-login` can hang: always `timeout 40 ssh -o BatchMode=yes -o ConnectTimeout=15
  -o IdentityAgent=none slurm-login '...'`, and watch jobs through their log files in
  `/mnt/home/logs/`, not by polling `squeue`.

## Shared working tree: running jobs import code from this directory

`~/avex` on the Slurm nodes is this checkout. DataLoader workers start lazily (at the first
batch, at the first validation pass, and per dataset in evaluation runs) and import the code as
it is on disk at that moment, while the main process holds objects built from the older code.

- Editing `avex/data/dataset.py`, the collater, or any class that is pickled to workers can
  crash jobs that are already running (this happened on 2026-11-26: adding an attribute that
  `Collater.__call__` read crashed a training run and several evaluation jobs).
- While jobs are running, only make backward-compatible edits to such classes: read new
  attributes with `getattr(self, "name", default)`, never remove or rename existing ones.
- Per-job environment changes (different torch build, alp-data branch) go into that job's own
  venv after `uv sync`; do not edit `pyproject.toml` / `uv.lock` for a single run.

## Cluster facts

- Since 2026-12-03 there is ONE H100 node (slurm-8x-h100-1; h100-2 is gone) with three partitions:
  - `h100-short`: max 4h, max 2 GPUs per person, front of the queue, 2 GPUs always kept free for it.
    Use for evaluations and quick checks.
  - `h100-80`: normal training, max 48h, max 6 GPUs in total across the group (QOSGrpGRES when
    full), never interrupted.
  - `h100-low`: no time limit, idle GPUs only; preempted (SIGTERM, 5 min to save) and requeued when
    short/80 need the GPUs. Needs `--requeue --open-mode=append` and a script that resumes from its
    last checkpoint (our training scripts do not auto-resume yet).
  - Whole node (8 GPUs): ask in #ask-eng for a booked window.
- `--time` is REQUIRED on h100-short and h100-80 (`--time=4` means 4 minutes; use `HH:MM:SS` or
  `D-HH:MM:SS`). At the time limit a job gets SIGTERM and only 30 s; `--signal=USR1@300` gives a
  5-minute warning.
- The `naturelm` QOS is gone: use `--qos=normal` (or omit `--qos`).
- H100 driver is now 580 (CUDA 13.0): the locked torch 2.11 wheel works as is. The cu126 reinstall
  in the H100 job scripts is no longer required but still works. The A100 node runs the locked build as is.
- H100 nodes give 24 CPUs per GPU.
- More eval/data pitfalls: `GOTCHAS.md`.

## Training data loading (measured 2026-11-26, one H100, 24 CPUs)

- alp-data reads cost ~100-135 ms per GCS file regardless of size (request latency, ~12 ms CPU),
  so 22 sequential workers give only ~170 clips/s. Fix in `avex/data/dataset.py` +
  `avex/data/segment_reader.py`, switched on per run under `audio_config.extra_config`:
  `fetch_threads` (thread pool per worker), `fast_gcs_reader` (pooled HTTPS GET) and
  `read_segment_seconds` / `read_segment_method: lean_range` (range-read only the training crop).
- With those plus a channels-last backbone the multi-head EfficientNet-B3 run went from
  0.68 to 3.6 steps/s at batch 256 and is GPU-bound. alp-data's ffmpeg time-range read is ~5x
  slower than a plain read (one process per clip): do not use it for training crops.
- The first ~50 steps of a run are served from the prefetch buffer and look faster than the
  steady state; measure throughput after step ~300.
- Do not `scancel` a job and submit its replacement to the same node in one command: the
  cancelled job's cleanup removed the new job's `/dev/shm` semaphores and its DataLoader workers
  died with `SemLock._rebuild ... FileNotFoundError` (2026-11-26). Cancel, wait ~1 minute, submit.
- Do NOT submit with `sbatch --export=ALL,VAR=...`: such a job start opens a login session on the node, and when it
  closes logind (RemoveIPC) deletes every /dev/shm object the user owns there, killing the DataLoader workers of the
  user's other running jobs (2026-12-04: job 110530's start killed a 6-GPU training run). Pass variables in the
  caller's environment instead: `VAR=1 CONFIG=... sbatch ...` (plain sbatch forwards the environment).
