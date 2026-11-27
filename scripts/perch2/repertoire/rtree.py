# ruff: noqa: DOC201
"""Minimal walker over the parse tree of the python `rdata` package.

Used instead of rdata's converter because the files hold S4 objects (tuneR `Wave`) and we only
need a data frame and the `left` / `samp.rate` / `bit` slots of each Wave.
"""

from __future__ import annotations

import numpy as np
from rdata.parser import RObjectType as T

NA_INT = -2147483648


def deref(o):  # noqa: ANN001, ANN201
    while o is not None and o.info.type == T.REF:
        o = o.referenced_object
    return o


def sym_name(o) -> str | None:  # noqa: ANN001
    o = deref(o)
    if o is None:
        return None
    v = o.value
    if hasattr(v, "value"):
        v = v.value
    return v.decode("utf8", "replace") if isinstance(v, bytes) else str(v)


def pairlist(o):  # noqa: ANN001, ANN201
    o = deref(o)
    while o is not None and o.info.type in (T.LIST, T.LANG):
        car, cdr = o.value
        yield sym_name(o.tag), deref(car)
        o = deref(cdr)


def attrs(o) -> dict:  # noqa: ANN001
    return dict(pairlist(o.attributes)) if o.attributes is not None else {}


def strvec(o) -> list:  # noqa: ANN001
    out = []
    for c in o.value:
        v = c.value if hasattr(c, "value") else c
        out.append(None if v is None else (v.decode("utf8", "replace") if isinstance(v, bytes) else str(v)))
    return out


def tname(o) -> str:  # noqa: ANN001
    return o.info.type.name


def rclass(o) -> list:  # noqa: ANN001
    a = attrs(o)
    return strvec(a["class"]) if "class" in a else []


def column(o) -> list:  # noqa: ANN001
    """Atomic vector / factor -> python list (None for NA)."""
    o = deref(o)
    t = o.info.type
    if t == T.STR:
        return strvec(o)
    if t in (T.INT, T.LGL):
        raw = np.ma.filled(np.ma.asarray(o.value), NA_INT).astype(np.int64)
        a = attrs(o)
        if "levels" in a:
            lev = strvec(a["levels"])
            return [None if v == NA_INT else lev[v - 1] for v in raw.tolist()]
        return [None if v == NA_INT else v for v in raw.tolist()]
    if t == T.REAL:
        raw = np.ma.filled(np.ma.asarray(o.value, dtype=float), np.nan)
        return [None if np.isnan(v) else v for v in raw.tolist()]
    return [f"<{t.name}>"] * (len(o.value) if hasattr(o.value, "__len__") else 1)


def dataframe(o):  # noqa: ANN001, ANN201
    import pandas as pd

    a = attrs(o)
    names = strvec(a["names"])
    return pd.DataFrame({n: column(c) for n, c in zip(names, o.value, strict=True)})


def describe(o, depth: int = 0, max_depth: int = 2) -> str:  # noqa: ANN001
    o = deref(o)
    a = attrs(o)
    cls = strvec(a["class"]) if "class" in a else []
    n = len(o.value) if hasattr(o.value, "__len__") else "-"
    s = f"{tname(o)} len={n} class={cls} attrs={sorted(a)}"
    if "names" in a:
        nm = strvec(a["names"])
        s += f" names[:12]={nm[:12]}"
    if o.info.type == T.VEC and depth < max_depth and len(o.value):
        s += "\n" + "  " * (depth + 1) + "[0] " + describe(o.value[0], depth + 1, max_depth)
    if o.info.type == T.S4 and depth < max_depth:
        for k, v in a.items():
            s += "\n" + "  " * (depth + 1) + f"@{k} " + describe(v, depth + 1, max_depth)
    return s
