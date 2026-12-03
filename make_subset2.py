import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

SRC = r"C:\mmctr\data"
DST = r"C:\mmctr\WWW2025_MMCTR_Challenge\data\MicroLens_1M_x2"

N = {"train": 300000, "valid": 30000}   # lignes visées
SEED = 2026

for nom, n in N.items():
    pf = pq.ParquetFile(SRC + "\\" + nom + ".parquet")
    total = pf.metadata.num_rows
    frac = n / total
    rng = np.random.default_rng(SEED)
    morceaux = []
    for batch in pf.iter_batches(batch_size=50000):
        masque = rng.random(batch.num_rows) < frac
        morceaux.append(batch.filter(pa.array(masque)))
    table = pa.Table.from_batches(morceaux)
    pq.write_table(table, DST + "\\" + nom + ".parquet")
    print(nom, ":", table.num_rows, "lignes sur", total)