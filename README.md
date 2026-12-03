# MM-CTR Challenge (WWW 2025 EReL@MIR, Track 2): Task 1 & 2, cascaded optimization

Student project for the Multimodal CTR Prediction Challenge
(https://www.codabench.org/competitions/5372).

- Author: **LEMRANI Amira**
- Codabench username: **amira_lemrani**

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
  train.parquet (random 4.9% sample) --> DIN CTR model (FuxiCTR 2.3.10) --> best epoch on validation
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
| train | 300,145 (random sample, seed 2026) | 6,155,540 | 4.9% |
| valid | 30,256 (random sample, seed 2026) | 340,220 | 8.9% |
| test | 343,025 | 343,025 | **100%** |

The model was trained on a laptop with 8 GB of RAM and no GPU, so only a part of the training data
was used (partial training was allowed; the full test set is always used for the final prediction).
All 91,717 items are kept in `item_info.parquet`.

## 4. Results

### Validation AUC (same data subset, same seed, 1 epoch unless noted)

| Run | Task 1 embedding | CTR model | AUC | logloss |
|---|---|---|---|---|
| Baseline | provided `item_emb_d128` | DIN | 0.661223 | 0.478644 |
| plain | concat + PCA | DIN | 0.663440 | 0.477764 |
| std | standardised features + PCA | DIN | 0.661437 | 0.479116 |
| **l2** | **L2-normalised BERT and CLIP + PCA** | DIN | **0.667123** | 0.477815 |
| l2 + mean pooling | same as l2 | DIN + mean of history embeddings (`src/DIN_mean.py`) | 0.665399 | 0.476720 |
| l2, 3 epochs | same as l2 | DIN, dropout 0.1 | epoch 1: 0.667123, **epoch 2: 0.670748 (best)**, epoch 3: 0.644750 (overfitting) | 0.485488 (best epoch) |
| **l2, 3 epochs, dropout 0.3** | same as l2 | DIN, `net_dropout: 0.3` | epoch 1: 0.659534, **epoch 2: 0.673796 (best)**, epoch 3: 0.652112 (overfitting) | 0.477988 (best epoch) |

### Codabench (full test set, 343,025 rows)

| Submission | Score |
|---|---|
| Baseline embeddings, DIN, 1 epoch | 0.6590 |
| l2 embeddings, DIN, 1 epoch | 0.6644 |
| l2 embeddings, DIN (dropout 0.1), best epoch (2) | not scored (platform blocked); validation AUC 0.6707 |
| l2 embeddings, DIN (dropout 0.3), best epoch (2) | not scored (platform blocked); validation AUC 0.6738 |

### Reading the results

- L2-normalising the text and image vectors before the PCA gave the best AUC of the three fusion
  variants tested, on validation and on the Codabench test set.
- The Task 2 architecture change tested (adding a mean of the history embeddings next to the DIN attention)
  did not improve AUC, so the architecture stays the baseline DIN. What was tuned for Task 2 is the training:
  the number of epochs (best epoch kept) and the dropout (0.3 instead of 0.1). The dropout 0.3 run gave the best
  validation AUC (0.6738) and a lower validation logloss (0.4780 vs 0.4855) than dropout 0.1.
- Every run was done once with a fixed seed, so small differences (about 0.002 AUC) should not be
  read as significant.

## 5. Reproduce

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
   The final run uses `config/test_dropout03.yaml` (`net_dropout: 0.3`, `epochs: 3`) with the same command.
5. `python prediction.py --config config/test_local --expid <expid printed in the training log> --gpu -1`
   writes `submission/prediction.csv` (columns `ID`, `Task1&2`) and a zip to upload on Codabench.

## 6. Repository content

| File | Role |
|---|---|
| `mmctr_results.ipynb` | notebook with the pipeline, the results tables and the charts (outputs included) |
| `task1_make.py` | Task 1: builds the 128-d item embeddings (variants `l2`, `plain`, `std`) |
| `make_subset2.py` | random train/validation subsets |
| `patch_din.py`, `src/DIN_mean.py` | Task 2 experiment (mean pooling of the history) |
| `src/DIN.py` | baseline DIN model (unchanged) |
| `prediction.py` | test prediction, column renamed to `Task1&2` |
| `config/test_local.yaml` | training configuration used |
| `results_log.csv` | validation AUC and logloss of the runs made with `test_local.yaml` |
| `config/test_dropout03.yaml` | final training configuration (dropout 0.3) |
| `results_log_dropout03.csv` | validation result of the final run |

## 7. Limitations

- Only 4.9% of the training data was used, so scores are not comparable with full-data leaderboard entries.
- Each configuration was run once; no repeated runs or hyper-parameter search.
- The Task 2 contribution is limited: the architecture was not improved; only the number of epochs and the dropout were chosen (one alternative dropout value tried).
- Scripts contain hard-coded Windows paths that must be edited.

## 8. Credits and license

- Baseline code: https://github.com/reczoo/WWW2025_MMCTR_Challenge (built on FuxiCTR, Apache License 2.0).
- Dataset: MicroLens-1M, Y. Ni et al., "A Content-Driven Micro-Video Recommendation Dataset at Scale", arXiv 2023.
- This repository is released under the Apache License 2.0.
