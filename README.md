# MM-CTR Challenge (WWW 2025 EReL@MIR, Track 2): Task 1 & 2, cascaded optimization

Student project for the Multimodal CTR Prediction Challenge
(https://www.codabench.org/competitions/5372).

- Author: **LEMRANI Amira**

**Final model:** `l2` item embeddings (Task 1) + baseline DIN with dropout 0.3 (Task 2), trained on 70% of the training data.
Validation AUC **0.7440** (logloss 0.4379) on the full validation set (340,220 rows).


## 1. What the challenge asks

Two separate, disjoint models, trained separately (no end-to-end training of both):

1. **Task 1, item embeddings:** one 128-dimensional vector per video, built only from the provided data
   (open-source models only, no external data).
2. **Task 2, CTR model:** a single neural network that predicts the click probability from the
   provided features and the Task 1 embeddings (no ensembles, no tree models, no extra features).

Ranking metric: AUC on the full test set (column name `Task1&2`).

## 2. Pipeline

```
item_raw_feature.parquet
   BERT text embedding (768-d)  --> L2-normalise --\
                                                    +--> concatenate (1792-d) --> PCA (128-d)
   CLIP-RN50 image embedding (1024-d) --> L2-normalise --/        |
                                                                   v
                              rescale to the scale of the provided embedding
                                                                   |
                                                                   v
                     item_info.parquet (column item_emb_d128, row 0 kept at zero)
                                                                   |
                                         (embeddings are fixed from here on)
                                                                   v
  train.parquet (random 70% sample, seed 2026)
        --> DIN CTR model (FuxiCTR 2.3.10) --> best epoch on validation
                                                                   |
                                                                   v
            test_unlabeled.parquet (100%) --> prediction.csv (ID, Task1&2) --> zip --> Codabench
```

Task 1 and Task 2 are trained in two separate steps: `task1_make.py` builds the embeddings,
then the CTR model is trained with those embeddings read as fixed input features.

## 3. Data used

Dataset: MicroLens_1M_x2 (https://modelscope.cn/datasets/reczoo/MicroLens_1M_x2/files).
The older x1 version contains leaked labels, so it is not used.

| Split | Rows used | Rows available | Share |
|---|---|---|---|
| train | 4,309,637 (random sample, seed 2026) | 6,155,540 | 70% |
| valid | 340,220 | 340,220 | **100%** |
| test | 343,025 | 343,025 | **100%** |

## 4. Results

Final model: `l2` embeddings, DIN, dropout 0.3, batch size 4096, Adam, up to 6 epochs with early stopping (patience 3).
Evaluated on the full validation set (340,220 rows).

| Metric | Value |
|---|---|
| **Validation AUC** | **0.743951** |
| Validation logloss | 0.437910 |
| Best epoch | 3 |
| Epochs run | 6 (early stop) |

Validation AUC per epoch:

| Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 |
|---|---|---|---|---|---|
| 0.729208 | 0.740407 | **0.743951** | 0.742407 | 0.729766 | 0.727350 |

The AUC peaks at epoch 3 and then falls (overfitting). The framework keeps the best epoch.

Submission file of the final model: `prediction.csv`, shape (343,025, 2), columns `ID`, `Task1&2`,
predicted click probability mean 0.194 (min 0.0002, max 0.918).

The notebook `mmctr_results.ipynb` shows these results with the code of the Task 1 embedding function and the AUC curve.

## 5. Architecture of the project

![Architecture of the project: Task 1 item embeddings (BERT + CLIP, L2-normalise, PCA to 128-d) then Task 2 DIN CTR model](architecture_mmctr.png)

## 6. Limitations

- Only 70% of the training data was used (the 100% run was not done), so the score is not comparable with full-data leaderboard entries.
- The final run was done once with a fixed seed; no repeated runs or hyper-parameter search.
- The best epoch is chosen on the validation set that is also reported, so the validation AUC is slightly optimistic.
- The final model was not scored on Codabench (platform blocked); its evidence is the validation AUC.
- The contribution of the `l2` embeddings was not re-measured against the provided embeddings in the final setup.
- The Task 2 architecture is the baseline DIN; only the number of epochs, the dropout and the amount of training data were chosen.

## 7. Credits and license

- Baseline code: https://github.com/reczoo/WWW2025_MMCTR_Challenge (built on FuxiCTR, Apache License 2.0).
- Dataset: MicroLens-1M, Y. Ni et al., "A Content-Driven Micro-Video Recommendation Dataset at Scale", arXiv 2023.
- This repository is released under the Apache License 2.0.
