import pyarrow.parquet as pq
pf = pq.ParquetFile(r"C:\mmctr\data\item_raw_feature.parquet")
t = next(pf.iter_batches(batch_size=2)).to_pandas()
for c in t.columns:
    v = t[c].iloc[0]
    n = len(v) if hasattr(v, "__len__") and not isinstance(v, str) else v
    print(c, type(v).__name__, n)