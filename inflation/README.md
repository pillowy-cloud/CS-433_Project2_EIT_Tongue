# 🎈 Inflation: reading the air pressure from the EIT skin 👅

In this part we try to guess how much the soft tongue is inflated (0 to 25 kPa)
from a single EIT frame. One frame is 16 x 16 = 256 voltages, and 208 of them
actually change (the other 48 are always zero).

To keep things honest, every result uses **leave-one-repetition-out**: we train on
2 of the 3 recorded repetitions, test on the one left out, and do this 3 times.
Hyperparameters are only ever picked using the training repetitions, never the test one.

## Files

| File | What it does | Outputs (in `results/`) | Time* |
|---|---|---|---|
| `common.py` | Shared code: data loading, scores, leave-one-repetition-out, plot. Not run on its own. | | |
| `baseline_models.py` | First look: mean, Ridge, PLS and random forest. | `inflation_results.csv`, `inflation_true_vs_pred.png` | 10 s |
| `compare_models.py` | 9 models compared with nested tuning, input choices, Ridge penalty, frame averaging, unseen pressures, sensor map. | `table_models.csv`, `table_preprocessing.csv`, `fig1`-`fig6` | 1-2 min |
| `tune_neural_network.py` | Neural network: learning rate x batch size x size grid, training curves, noise augmentation. | `table_nn_hyperparams.csv`, `table_augmentation.csv`, `fig7` | 3 min |
| `select_channels.py` | How many measurement channels are needed and which ones (recursive feature elimination). | `table_channels_curve.csv`, `table_channels_ranking.csv`, `channels_summary.txt`, `fig8`-`fig10` | 1-2 min |
| `check_linearity.py` | Is the voltage-pressure relationship a straight line? | `linearity_summary.txt`, `fig17`-`fig21` | 10 s |
| `prediction_uncertainty.py` | Error bars from model ensembles, calibration, and an "unfamiliar input" alarm tested on bent + inflated recordings. | `table_confidence.csv`, `fig11`-`fig16` | 2 min |

\*Roughly, on a 4-core laptop. The scripts don't depend on each other, so you can run
them in any order. We list them in the same order as the report.

## Installation

We ran everything with **Python 3.11.5** and the library versions below (they are also
in `requirements.txt`). To install them:

```
pip install -r requirements.txt
```

| Library | Version tested | Used for |
|---|---|---|
| numpy | 1.24.3 | arrays and maths |
| scipy | 1.11.1 | normal distribution quantiles (`prediction_uncertainty.py`) |
| scikit-learn | 1.3.0 | all models, scaling, PCA/PLS, grid search, RFE, Ledoit-Wolf |
| matplotlib | 3.7.2 | figures |

## Data

The data is in `../data/MLdata-20261121.zip`: unzip it there first (see `../data/README.md`).
The scripts look for it here (paths relative to this `inflation` folder):

```
../data/MLdata-20261121/
    04-inflation/            1-00.txt ... 3-25.txt   (18 files)
    05-inflation-bending/
        4cm+10kPa_20261208_150025/   eit.txt, pressure.csv, motor.csv, events.csv
        6cm+15kPa_20261208_150315/   eit.txt, pressure.csv, motor.csv, events.csv
```

* `04-inflation`: file `R-PP.txt` = repetition R (1-3) at pressure PP kPa (0, 5, ..., 25).
  Two header lines (`#`), then 100 frames per file:
  `mean_diff <tab> median_diff <tab> v1,...,v256,`. Only the 256 values are used.
* `05-inflation-bending`: two recordings where the tongue is bent and inflated at the
  same time, only used by `prediction_uncertainty.py`. They were recorded 17 days after
  the training data, so the script re-zeroes each one with its own at-rest frames.

If you keep the data somewhere else, no problem: just pass the folder with `--data`
(and `--bend`).

## How to run

Open a terminal in the `inflation` folder and run:

```
python baseline_models.py
python compare_models.py
python tune_neural_network.py
python select_channels.py
python check_linearity.py
python prediction_uncertainty.py
```

Options (all scripts): `--data <folder>` for the inflation files, `--out <folder>` for the
results (default `results`). Extra options: `--epochs` (`tune_neural_network.py`, default 100),
`--bend <folder>` and `--keep-cycle1` (`prediction_uncertainty.py`). `python <script> -h`
lists them.

All the random parts (model starts, bootstrap, PCA) use fixed seeds, so if you run a
script twice you get the same numbers.

## Main results

In short: a plain Ridge regression already gets within about 1 kPa, and averaging a few
frames makes it even better.

| Model (leave-one-repetition-out) | RMSE (kPa) |
|---|---|
| Ridge regression | 0.87 |
| Neural network (MLP, tuned) | 0.84 |
| Ridge, prediction averaged over 5 frames | 0.59 |
| Ridge on the best 20 of 208 channels | 0.95 |

## References

* F. Pedregosa et al., "Scikit-learn: Machine Learning in Python", *Journal of Machine Learning Research*, 12, 2825-2830, 2011.
* C. R. Harris et al., "Array programming with NumPy", *Nature*, 585, 357-362, 2020.
* P. Virtanen et al., "SciPy 1.0: fundamental algorithms for scientific computing in Python", *Nature Methods*, 17, 261-272, 2020.
* J. D. Hunter, "Matplotlib: A 2D graphics environment", *Computing in Science & Engineering*, 9(3), 90-95, 2007.
* I. Guyon, J. Weston, S. Barnhill, V. Vapnik, "Gene selection for cancer classification using support vector machines", *Machine Learning*, 46, 389-422, 2002 (recursive feature elimination).
* O. Ledoit, M. Wolf, "A well-conditioned estimator for large-dimensional covariance matrices", *Journal of Multivariate Analysis*, 88(2), 365-411, 2004 (noise covariance in the alarm).
* B. Lakshminarayanan, A. Pritzel, C. Blundell, "Simple and scalable predictive uncertainty estimation using deep ensembles", *NeurIPS*, 2017 (ensemble error bars).
