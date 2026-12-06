"""Print the selection-table columns and value counts of xeno_canto_strong (call-type study sanity check)."""

from collections import Counter
from io import StringIO

import pandas as pd
import polars as pl
from alp_data.dataset import DatasetConfig, dataset_from_config

import avex.data.dataset  # noqa: F401

ds, _ = dataset_from_config(DatasetConfig(dataset_name="xeno_canto_strong", split="all", sample_rate=32000))
df = ds._data._df if hasattr(ds._data, "_df") else ds._data
df = df.collect() if isinstance(df, pl.LazyFrame) else df
df = df.to_pandas() if hasattr(df, "to_pandas") else pd.DataFrame(df)
print("columns", list(df.columns))
cols = Counter()
vals: dict[str, Counter] = {}
for raw in df["selection_table"].tolist()[:3000]:
    if not isinstance(raw, str):
        continue
    st = pd.read_csv(StringIO(raw), sep="\t")
    cols.update(st.columns)
    for c in st.columns:
        if st[c].dtype == object and c not in ("Species",):
            vals.setdefault(c, Counter()).update(st[c].astype(str).tolist())
print("selection table columns", cols.most_common())
for c, v in vals.items():
    print(c, len(v), v.most_common(30))
print(df["selection_table"].iloc[0][:1500])
for c in df.columns:
    if df[c].dtype == object and c not in ("selection_table",):
        print("rowcol", c, df[c].astype(str).value_counts().head(8).to_dict())
