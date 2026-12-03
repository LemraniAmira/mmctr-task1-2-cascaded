import numpy as np, pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression

raw = pd.read_parquet(r"C:\mmctr\data\item_raw_feature.parquet",
                      columns=["item_id", "txt_emb_BERT", "img_emb_CLIPRN50"])
info = pd.read_parquet(r"C:\mmctr\data\item_info.parquet",
                       columns=["item_id", "item_emb_d128"])
print("raw:", raw.shape, "| info:", info.shape)
print("ids raw min/max:", raw.item_id.min(), raw.item_id.max(), "| uniques:", raw.item_id.is_unique)
print("premier id de info:", info.item_id.iloc[0], "| ids de info absents de raw:",
      sorted(set(info.item_id) - set(raw.item_id))[:5])

# alignement : l'embedding fourni pour chaque item de raw
E = np.stack(info.set_index("item_id").loc[raw.item_id, "item_emb_d128"].values).astype(np.float32)
T = np.stack(raw.txt_emb_BERT.values).astype(np.float32)
I = np.stack(raw.img_emb_CLIPRN50.values).astype(np.float32)
print("formes:", T.shape, I.shape, E.shape)

X = np.concatenate([T, I], axis=1)
Z = PCA(n_components=128, random_state=0).fit_transform(X)

# si E est une PCA de la concatenation, une transformation lineaire de Z doit presque la reproduire
n = 20000
lr = LinearRegression().fit(Z[:n], E[:n])
print("R2 (ma PCA -> embedding fourni):", round(lr.score(Z[n:2*n], E[n:2*n]), 4))