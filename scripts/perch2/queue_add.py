#!/usr/bin/env python3
# ruff: noqa: E501
"""Add experiments to the fast-benchmark queue (runs/perch2/fast/queue.txt), served by scripts/perch2/fast_queue.sh.

  python3 scripts/perch2/queue_add.py front NAME [NAME ...]   # ahead of everything that is waiting
  python3 scripts/perch2/queue_add.py back  NAME [NAME ...]
A NAME is an experiment made with `fast_exp.py make`, or a full `raw|<job name>|<export string>|<job script>` line.
Names already waiting in the queue are not added twice. The file is replaced atomically.
"""

import os
import sys

Q = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "runs/perch2/fast/queue.txt"
)
where, names = sys.argv[1], sys.argv[2:]
assert where in ("front", "back") and names, __doc__
rows = [r for r in open(Q).read().split("\n") if r.strip()]
new = [n for n in names if n not in rows]
for n in new:
    if not n.startswith("raw|") and not os.path.exists(
        os.path.join(os.path.dirname(Q), "../../../configs/run_configs/perch2/fast", n + ".yml")
    ):
        sys.exit(f"no config for {n}: run fast_exp.py make first")
rows = new + rows if where == "front" else rows + new
tmp = Q + f".{os.getpid()}.tmp"
open(tmp, "w").write("\n".join(rows) + "\n")
os.replace(tmp, Q)
print(f"added {len(new)} ({where}); queue length {len(rows)}")
