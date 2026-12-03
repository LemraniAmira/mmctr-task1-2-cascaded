import sys, os, shutil
import numpy as np, pandas as pd
import pyarrow as pa, pyarrow.parquet as pq
from sklearn.decomposition import PCA

variant = sys.argv[1] if len(sys.argv) > 1 else "l2"
RAW  = r"C:\mmctr\data\item_raw_feature.parquet"
ORIG = r"C:\mmctr\item_info_ORIGINAL.parquet"
DST  = r"C:\mmctr\WWW2025_MMCTR_Challenge\data\MicroLens_1M_x2\item_info.parquet"
if not os.path.exists(ORIG):
    shutil.copy(DST, ORIG)          # sauvegarde de l'original

raw = pd.read_parquet(RAW, columns=["item_id", "txt_emb_BERT", "img_emb_CLIPRN50"])
T = np.stack(raw.txt_emb_BERT.values).astype(np.float32)
I = np.stack(raw.img_emb_CLIPRN50.values).astype(np.float32)

orig = pq.read_table(ORIG)
ids = orig.column("item_id").to_numpy()
E_old = np.stack(orig.column("item_emb_d128").to_pylist()).astype(np.float32)

if variant == "l2":
    T = T / np.linalg.norm(T, axis=1, keepdims=True).clip(1e-8)
    I = I / np.linalg.norm(I, axis=1, keepdims=True).clip(1e-8)
    X = np.concatenate([T, I], axis=1)
elif variant == "std":
    X = np.concatenate([T, I], axis=1)
    X = (X - X.mean(0)) / (X.std(0) + 1e-8)
elif variant == "plain":
    X = np.concatenate([T, I], axis=1)
else:
    raise SystemExit("variante inconnue: plain, l2 ou std")

Z = PCA(n_components=128, random_state=0).fit_transform(X).astype(np.float32)
Z = Z / Z.std() * E_old[1:].std()   # meme echelle que l'embedding fourni

pos = pd.Series(np.arange(len(ids)), index=ids)
new = np.zeros_like(E_old)
new[pos.loc[raw.item_id.values].values] = Z
print("premiere ligne a zero:", bool(np.allclose(new[0], 0)), "| forme:", new.shape)

ftype = orig.schema.field("item_emb_d128").type
col = orig.schema.get_field_index("item_emb_d128")
out = orig.set_column(col, "item_emb_d128", pa.array(new.tolist(), type=ftype))
pq.write_table(out, DST)
print("ecrit:", DST, "| variante:", variant)