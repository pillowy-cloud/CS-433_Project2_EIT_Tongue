# Gesture classification from EIT on a soft robotic tongue

Code for the classification part (task 1) of our CS-433 Project 2 (ML4Science, in collaboration with the EPFL CREATE Lab). A soft robotic tongue has a hydrogel skin read by electrical impedance tomography (EIT, 16 electrodes, 256 measurements per frame). We recognise 8 gestures (rest, bending up / down / left / right, inflate left / right / both) from a single EIT frame, compare 8 classifiers under a time-aware evaluation, and study how much training data and how many channels the final model needs.

## Setup

Python 3.13 with the packages in the `requirements.txt` at the root of the repository (only numpy, pandas, scikit-learn and matplotlib are used here):

```
pip install -r ../requirements.txt
```

Everything runs on a laptop CPU in about one minute.

## Data

The data are in `../data/MLdata-20261121.zip` (see `../data/README.md`). They were recorded and provided by the
CREATE Lab. The scripts read them from `../data/MLdata-20261121/01-classification/` (set by `data_dir` in `helpers.py`)
with the shared loader `../src/data_loader.py`.

| folder | content |
| --- | --- |
| `01-classification/` | one file per gesture (`<label>_<name>.txt`, label 0-7), 100 consecutive frames each, 256 comma-separated values per line |

Unlike the task 2 files, there is no header and no baseline: the classifiers use the raw voltages.

## How to run

```
python run_all.py   # everything
```

Run this command from inside `classification/`. From the root of the repository, `python run.py --task classification`
reproduces only the final model score.

The scripts can also be run one by one in the order of the table. `diagnostics.py` reads the hyper-parameters
written by `compare_models.py`. Tables go to `results/tables/` (csv) and figures to `results/figures/` (png).

| file | what it does |
| --- | --- |
| `explore_data.py` | mean map of every gesture relative to rest, gesture separation vs drift inside a recording, PCA |
| `compare_models.py` | tuning and comparison of 8 classifiers with temporal CV, random vs temporal CV, train-early / test-late check, choice of the final model, held-out test score and confusion matrix |
| `diagnostics.py` | learning curve: accuracy against the number of training frames per gesture |
| `select_channels.py` | channel ranking (Fisher score), map of the informative channels, accuracy with the k best channels |
| `helpers.py` | settings, data loading (through `../src`), plotting and saving helpers |
| `models.py` | model definitions, grids and the final model |

## Method

Preprocessing. The 48 channels that are zero in every frame are removed, which leaves 208 features
(raw voltages, no baseline). Features are standardised inside each training fold.

Evaluation. Each gesture is a single continuous recording of 100 frames. Consecutive frames are not more similar than any two frames of the same recording (lag-1 correlation ≈ 0), but all frames of a gesture come from the same session. We therefore test on the end of every recording rather than on random frames:

- the last 20 % of every recording (160 frames) are held-out test frames, used once at the very end;
- every model is tuned by a grid search with 5-fold temporal block CV on the remaining 600 development
  frames (each fold tests on one time block of every recording, with a gap of 5 frames removed around it);
- an extra check trains on frames 0-39 and tests on frames 60-99 of every recording (robustness to drift).

Models and grids.

| model | grid |
| --- | --- |
| Dummy (most frequent) | none (baseline) |
| LDA (lsqr solver) | shrinkage in {Ledoit-Wolf (auto), 0.01, 0.1, 0.5} |
| Logistic regression | C in {0.001, 0.01, 0.1, 1, 10} |
| Linear SVM | C in {0.001, 0.01, 0.1, 1} |
| k-NN | k in {1, 5, 15, 31}, uniform or distance weights |
| SVM, RBF kernel | C in {1, 10, 100}, gamma in {1e-4, 1e-3, scale} |
| MLP | (64) or (128, 64) hidden units, alpha in {0.001, 0.1, 1} |
| Random forest | 300 trees, max_features in {sqrt, 0.3}, min_samples_leaf in {1, 5} |

Model choice. As in `bending/`, we use the one-standard-error rule (Hastie et al., 2009, sec. 7.10) with the
simplicity order LDA, logistic regression, linear SVM, k-NN, RBF SVM, MLP, random forest. LDA has the best
CV accuracy (1.000, no error in any fold), so it is chosen, with Ledoit-Wolf shrinkage.

## Main results

Accuracy per frame (development: 5-fold temporal CV, mean ± std over folds):

| model | temporal CV | held-out test | train 0-39, test 60-99 |
| --- | --- | --- | --- |
| Dummy (most frequent) | 0.125 | 0.125 | 0.125 |
| LDA (final model) | 1.000 ± 0.000 | 1.000 | 0.997 |
| Logistic regression (C = 0.1) | 0.985 ± 0.011 | 0.994 | 0.981 |
| Linear SVM (C = 0.01) | 0.990 ± 0.012 | 0.994 | 0.975 |
| k-NN (k = 15, distance) | 0.815 ± 0.021 | 0.838 | 0.825 |
| RBF SVM (C = 10, gamma = 1e-3) | 0.992 ± 0.009 | 1.000 | 0.978 |
| MLP (128-64, alpha = 1) | 0.990 ± 0.008 | 0.994 | 0.988 |
| Random forest | 0.998 ± 0.003 | 1.000 | 0.997 |

- The gestures are easy to separate: every model except k-NN is above 98 %. LDA fits the data well because each
  gesture shifts the voltages by a fixed pattern on top of noise that looks the same for all gestures. k-NN is
  much worse because its distance gives the same weight to the noisy channels as to the informative ones.
- A random 5-fold split gives almost the same accuracy as the temporal split here (0.995-1.000 vs 0.985-1.000,
  `random_split_vs_temporal.csv`), because the classes are very far apart. We still keep the temporal split,
  which is the only fair one for a single recording per class.
- Learning curve: with the first 10 frames of each gesture, LDA reaches 0.98 on frames 60-99. With only 2 frames
  per gesture its covariance estimate breaks down (0.09); from 3 frames on it is the best model.
- About 32 of the 208 channels (highest Fisher scores) give 0.99 test accuracy and 64 give 1.00. The most
  informative channels lie next to the injection pair (just above the grey diagonal of the 16 x 16 map), e.g. I2-M4, I1-M3, I6-M9.

## Notes

- Each gesture comes from a single recording of one session, so the test frames come from the same recordings as
  the training frames (later in time). The scores say how well the model separates these 8 recordings over time,
  not how well it would do on a new session; new recordings of the same gestures would be needed for that.
- The recordings show no clear drift: the difference between the first and last 10 frames (0.040–0.056) is about what frame-to-frame noise alone gives (0.039–0.043).
- Everything is deterministic (seed 0).

## Libraries

- NumPy (Harris et al., 2020), pandas (McKinney, 2010), Matplotlib (Hunter, 2007)
- scikit-learn (Pedregosa et al., 2011), for every model

Hastie, T., Tibshirani, R. and Friedman, J. (2009). The Elements of Statistical Learning, 2nd ed. Springer.
Ledoit, O. and Wolf, M. (2004). A well-conditioned estimator for large-dimensional covariance matrices. Journal of Multivariate Analysis, 88(2), 365-411.
