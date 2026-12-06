"""Union of the A2O clip prefixes in GCS, deduplicated by <recording_id>/<offset>.flac (first prefix wins).

Usage: python union_list.py <out list> <gs prefix> [<gs prefix> ...]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from upload_tree import list_prefix  # noqa: E402

seen, n_in = {}, {}
for p in sys.argv[2:]:
    objs = list_prefix(p)
    n_in[p] = len(objs)
    for rel in objs:
        if rel.endswith(".flac") and rel.count("/") == 1:
            seen.setdefault(rel, f"{p.rstrip('/')}/{rel}")
with open(sys.argv[1], "w") as fh:
    fh.write("\n".join(seen[k] for k in sorted(seen)) + "\n")
print("prefix objects:", n_in, "| union:", len(seen))
