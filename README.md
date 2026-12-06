# MM-CTR Challenge (WWW 2025 EReL@MIR, Track 2): Task 1 & 2, cascaded optimization

Student project for the Multimodal CTR Prediction Challenge
(https://www.codabench.org/competitions/5372).

- Author: **LEMRANI Amira**
- Codabench username: **amira_lemrani**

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
  train.parquet (random sample: 4.9% on the laptop, up to 70% on Kaggle)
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

| Setup | Split | Rows used | Rows available | Share |
|---|---|---|---|---|
| Laptop (CPU) | train | 300,145 (random sample, seed 2026) | 6,155,540 | 4.9% |
| Laptop (CPU) | valid | 30,256 (random sample, seed 2026) | 340,220 | 8.9% |
| Laptop (CPU) | test | 343,025 | 343,025 | **100%** |
| Kaggle (GPU), final | train | 4,309,637 (random sample, seed 2026) | 6,155,540 | 70% |
| Kaggle (GPU), final | valid | 340,220 | 340,220 | **100%** |
| Kaggle (GPU), final | test | 343,025 | 343,025 | **100%** |

The first series of runs was done on a laptop with 8 GB of RAM and no GPU, so only a part of the training data
was used. The second series was done on Kaggle (GPU), which allowed 50% and 70% of the training data and the
full validation set. Partial training was allowed; the full test set is always used for the final prediction.
All 91,717 items are kept in `item_info.parquet`.

## 4. Results

### 4.1 Laptop runs: validation AUC (4.9% of train, same subset, same seed, 1 epoch unless noted, 30,256 validation rows)

| Run | Task 1 embedding | CTR model | AUC | logloss |
|---|---|---|---|---|
| Baseline | provided `item_emb_d128` | DIN | 0.661223 | 0.478644 |
| plain | concat + PCA | DIN | 0.663440 | 0.477764 |
| std | standardised features + PCA | DIN | 0.661437 | 0.479116 |
| **l2** | **L2-normalised BERT and CLIP + PCA** | DIN | **0.667123** | 0.477815 |
| l2 + mean pooling | same as l2 | DIN + mean of history embeddings (`src/DIN_mean.py`) | 0.665399 | 0.476720 |
| l2, 3 epochs | same as l2 | DIN, dropout 0.1 | epoch 1: 0.667123, **epoch 2: 0.670748 (best)**, epoch 3: 0.644750 (overfitting) | 0.485488 (best epoch) |
| l2, 3 epochs, dropout 0.3 | same as l2 | DIN, `net_dropout: 0.3` | epoch 1: 0.659534, **epoch 2: 0.673796 (best)**, epoch 3: 0.652112 (overfitting) | 0.477988 (best epoch) |

### 4.2 Kaggle runs: more training data (`l2` embeddings, DIN, dropout 0.3, full validation set of 340,220 rows)

| Share of train | Train rows | Batch size | Epochs run | Best epoch | Validation AUC | Validation logloss |
|---|---|---|---|---|---|---|
| 4.9% | 300,293 | 1024 | 3 | 2 | 0.6698 | 0.4756 |
| 50% | 3,079,186 | 4096 | 6 (early stop) | 3 | 0.733659 | 0.444507 |
| **70%** | **4,309,637** | 4096 | 6 (early stop) | 3 | **0.743951** | **0.437910** |

Validation AUC per epoch:

| Share of train | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 |
|---|---|---|---|---|---|---|
| 4.9% | 0.6544 | 0.6698 | 0.6515 | | | |
| 50% | 0.722530 | 0.731302 | **0.733659** | 0.728913 | 0.710902 | 0.707754 |
| 70% | 0.729208 | 0.740407 | **0.743951** | 0.742407 | 0.729766 | 0.727350 |

The validation numbers of 4.1 (30,256 rows) and 4.2 (340,220 rows) are **not directly comparable**.
In 4.2, the 4.9% run used batch size 1024 and the others 4096, so the batch size also changed with the data size.

### 4.3 Codabench (full test set, 343,025 rows)

| Submission | Score |
|---|---|
| Baseline embeddings, DIN, 1 epoch (4.9% of train) | 0.6590 |
| l2 embeddings, DIN, 1 epoch (4.9% of train) | 0.6644 |
| l2 embeddings, DIN (dropout 0.1), best epoch (2), 4.9% of train | not scored (platform blocked); validation AUC 0.6707 |
| l2 embeddings, DIN (dropout 0.3), best epoch (2), 4.9% of train | not scored (platform blocked); validation AUC 0.6738 |
| l2 embeddings, DIN (dropout 0.3), best epoch (3), 50% of train | not scored (platform blocked); validation AUC 0.7337 |
| l2 embeddings, DIN (dropout 0.3), best epoch (3), 70% of train (final) | not scored (platform blocked); validation AUC 0.7440 |

The Codabench platform was blocked, so the 50% and 70% models were not scored. As agreed with the instructor, their results are reported
with the validation AUC (full validation set, 340,220 rows) computed by the training framework. Prediction files in the required format
(343,025 rows, columns `ID` and `Task1&2`, probabilities between 0.0002 and 0.92, mean 0.19 for the 70% model) were generated.

### 4.4 Reading the results

- L2-normalising the text and image vectors before the PCA gave the best AUC of the three fusion
  variants tested, on validation and on the Codabench test set (4.9% of the training data).
- The Task 2 architecture change tested (adding a mean of the history embeddings next to the DIN attention)
  did not improve AUC, so the architecture stays the baseline DIN. What was tuned for Task 2 is the training:
  the number of epochs (best epoch kept), the dropout (0.3 instead of 0.1) and the amount of training data.
- Using more training data was the largest improvement: the validation AUC went from 0.6698 (4.9%) to
  0.7337 (50%) and 0.7440 (70%). The gain from 50% to 70% (+0.010) is smaller than from 4.9% to 50%.
- In every run the AUC peaks at epoch 2 or 3 and then falls while the training loss keeps decreasing
  (overfitting). The framework keeps the best epoch.
- Every run was done once with a fixed seed, so small differences (about 0.002 AUC) should not be
  read as significant. The best epoch is chosen on the validation set that is also reported, so the
  validation AUC is slightly optimistic.

## 5. Reproduce

### 5.1 Laptop (CPU)

Environment used: Windows, Python 3.11, torch 2.13.0 (CPU), fuxictr 2.3.10
(the baseline README recommends Python 3.12.3).

```
pip install -r requirements.txt
pip install torch==2.13.0
```

1. Download MicroLens_1M_x2 and put the five parquet files in `data/MicroLens_1M_x2/`.
2. `python make_subset2.py` builds the random train/validation subsets
   (edit the paths at the top of the script; the full test file is used as is).
3. `python task1_make.py l2` writes the new 128-d embeddings into `item_info.parquet`
   (the original file is saved first, and row 0 stays at zero).
   Other variants: `plain`, `std`.
4. `python run_param_tuner.py --config config/test_local.yaml --gpu -1` trains the CTR model
   (batch size 1024, `num_workers: 0`; a batch size of 8192 stopped silently on an 8 GB machine).
   The dropout 0.3 run uses `config/test_dropout03.yaml` (`net_dropout: 0.3`, `epochs: 3`) with the same command.
5. `python prediction.py --config config/test_local --expid <expid printed in the training log> --gpu -1`
   writes `submission/prediction.csv` (columns `ID`, `Task1&2`) and a zip to upload on Codabench.

### 5.2 Kaggle (GPU), final runs

Environment: Kaggle notebook with a GPU, the baseline code cloned from
https://github.com/reczoo/WWW2025_MMCTR_Challenge, fuxictr 2.3.10.

1. Upload `train.parquet`, `valid.parquet`, `test_unlabeled.parquet`, `item_info.parquet` and the `l2` embeddings
   file produced by `task1_make.py` as a private Kaggle dataset, and copy them to `data/MicroLens_1M_x2/`.
   The `l2` file replaces `item_info.parquet`.
2. Sample the training set with a fixed seed (2026): keep each row with probability 0.7 (4,309,637 rows).
3. Use the baseline tuner config with this `tuner_space`:

```
tuner_space:
    embedding_dim: 32
    embedding_regularizer: 1.e-6
    net_regularizer: 0
    net_dropout: 0.3
    dnn_hidden_units: [[1024, 512, 256]]
    din_use_softmax: true
    learning_rate: 1.e-3
    batch_size: 4096
    num_workers: 3
    epochs: 6
```

4. Delete `feature_map.json`, `feature_processor.pkl` and `feature_vocab.json` in `data/MicroLens_1M_x2/`
   when the data changes, then run `python run_param_tuner.py --config <config>.yaml --gpu 0`
   (about 6 minutes per epoch with 70% of the data; early stopping with patience 3).
5. `python prediction.py --config <config> --expid <expid printed in the training log> --gpu 0`
   (the column of the submission must be named `Task1&2`).

## 6. Repository content

| File | Role |
|---|---|
| `mmctr_results.ipynb` | notebook with the pipeline, the results tables and the charts (outputs included) |
| `task1_make.py` | Task 1: builds the 128-d item embeddings (variants `l2`, `plain`, `std`) |
| `make_subset2.py` | random train/validation subsets (laptop) |
| `patch_din.py`, `src/DIN_mean.py` | Task 2 experiment (mean pooling of the history) |
| `src/DIN.py` | baseline DIN model (unchanged) |
| `prediction.py` | test prediction, column renamed to `Task1&2` |
| `config/test_local.yaml` | training configuration used on the laptop |
| `results_log.csv` | validation AUC and logloss of the runs made with `test_local.yaml` |
| `config/test_dropout03.yaml` | laptop configuration with dropout 0.3 |
| `results_log_dropout03.csv` | validation result of the laptop dropout 0.3 run |
| `results_log_kaggle.csv` | validation AUC and logloss of the Kaggle runs (4.9%, 50%, 70% of train) |

## 7. Limitations

- Only 70% of the training data was used (the 100% run was not done), so scores are not comparable with full-data leaderboard entries.
- The comparison between the provided embeddings and the `l2` embeddings was made only with 4.9% of the training data;
  it was not repeated with 50% or 70%, so it is not shown that `l2` still helps at that size.
- Each configuration was run once; no repeated runs or hyper-parameter search.
- The Task 2 contribution is limited: the architecture was not improved; only the number of epochs, the dropout (one alternative value tried) and the amount of training data were chosen.
- The 50% and 70% models were not scored on Codabench; their evidence is the validation AUC.
- Scripts contain hard-coded Windows paths that must be edited.

## 8. Credits and license

- Baseline code: https://github.com/reczoo/WWW2025_MMCTR_Challenge (built on FuxiCTR, Apache License 2.0).
- Dataset: MicroLens-1M, Y. Ni et al., "A Content-Driven Micro-Video Recommendation Dataset at Scale", arXiv 2023.
- This repository is released under the Apache License 2.0.
