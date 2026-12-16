# Bending estimation from EIT on a soft robotic tongue

Code for the bending part of our CS-433 Project 2 (ML4Science, in collaboration with the EPFL CREATE Lab). A soft robotic tongue has a hydrogel skin read by electrical impedance tomography (EIT, 16 electrodes, 256 measurements per frame). A tendon bends the tongue up or down. We predict the tendon displacement from a single EIT frame, use one model for both bending directions, show why a linear model is enough, and characterise drift, hysteresis and repeatability on continuous recordings.

## Setup

Python 3.12 with the packages in the `requirements.txt` at the root of the repository:

```
pip install -r ../requirements.txt
```

Everything runs on a laptop CPU.

## Data

The data are in ../data/MLdata-20261121.zip (see `../data/README.md`). They were recorded and provided by the
CREATE Lab. The bending scripts read them from `../data/MLdata-20261121/` (set by `data_dir` in `helpers.py`).

| folder | content |
| --- | --- |
| `02-bending-up-angle/`, `03-bending-down-angle/` | static recordings: one file per tendon displacement (0-6 cm), 100 frames each, plus an extra rest file `00.txt` |
| `06-hysteresis/` | three continuous recordings where the motor goes from -270 to +270 deg and back in 45 or 90 deg steps |
| `07-repeatability/` | twenty cycles of bend to 270 deg, inflate, vent, return to 0 deg |

Each static file has a header line, a baseline line and one line per frame (`mean_diff`, `median_diff`
and the 256 values). The continuous recordings have `eit.txt` (with a time column), `motor.csv`,
`pressure.csv`, `events.csv` and `meta.json`.

## How to run

```
python run_all.py             # everything, about 11 minutes
python run_all.py --skip-cnn  # without the CNN, about 7 minutes

```

Run these commands from inside `bending/`. From the root of the repository, `python run.py --task bending`
reproduces only the final model score.

The scripts can also be run one by one in the order of the table. `improvements.py` reuses the
predictions written by `compare_models.py`, and `recordings_models.py` reads tables written by
`recordings_analysis.py`. Tables go to `results/tables/` (csv) and figures to `results/figures/` (png).

| file | what it does |
| --- | --- |
| `explore_data.py` | sessions, dead channels, noise and SNR per channel, mean maps, global response, Spearman maps, PCA |
| `compare_models.py` | random split vs leave-one-level-out, comparison of 7 models, choice of the common model, predicted vs true, frame averaging, nested selection of the model family |
| `diagnostics.py` | Ridge validation curve and learning curves (more levels vs more frames) |
| `improvements.py` | channel selection, PCA, kernel ridge, larger SVR grid, XGBoost, training on averaged frames, ensemble, small CNN |
| `train_final_model.py` | fits and saves the final Ridge model of each direction and plots its coefficients |
| `sensor_characterisation.py` | detection limit, linear range, sensitivity, resolution, repeatability (uses 0-6 cm) |
| `physics_linearity.py` | per-channel linearity and SVD rank of the bending response |
| `signed_model.py` | one model with a signed target for both directions, and the channels that separate them |
| `recordings_analysis.py` | drift, drift correction, hysteresis loops, cycle-to-cycle repeatability |
| `recordings_models.py` | angle prediction on the continuous recordings with and without branch memory, also tested on a different recording |
| `helpers.py` | settings, data loading, plotting and saving helpers |
| `evaluation.py` | cross-validation, metrics and the model selection rule |
| `models.py`, `cnn.py` | model definitions |
| `recordings.py` | reading and preprocessing of the continuous recordings |

## Method

Preprocessing. We use dV = V - B (frame minus the baseline stored in the same file). 48 of the 256
channels are zero in every frame (measurements that share an electrode with the injection pair) and are
removed, which leaves 208 features. Features are standardised inside each training fold. The two summary
columns of the files are dropped (they are the mean and median of dV).

Working range. Below 2 cm the sensor cannot tell the levels apart: the response at 0 and 1 cm is the same
within noise and the detection limit is 2 cm with 10-frame means (3 cm for single frames in bending up,
`sensor_characterisation.py`). Following our supervisor, the models are trained and evaluated on 2-6 cm only, where the response is linear. This is set by
`min_level_cm` in `helpers.py` (set it to 0 to use every level).

Evaluation. Each level is a single recording, so a random split of the frames puts every test level in the
training set and gives an optimistic error (Ridge MAE 0.34 and 0.22 cm with a random 80/20
split, against 0.42 and 0.22 cm when the level is held out). Every result on the static data therefore uses
leave-one-level-out: each tendon displacement is predicted by a model that never saw it (5 folds on 2-6 cm).
Hyper-parameters are chosen by a second leave-one-level-out inside the training levels (nested CV).
On the continuous recordings we leave one cycle out, and we also train on one recording and test on another.

Models and grids.

| model | grid |
| --- | --- |
| Dummy (mean), RMS(dV) + linear regression | none (baselines) |
| Ridge | alpha in 11 log-spaced values from 0.1 to 10^4 |
| PLS | 1, 2, 3, 5, 8, 12 components |
| SVR, RBF kernel | C in {1, 10, 100}, gamma in {1e-4, 1e-3, scale} |
| Random forest | 300 trees, min_samples_leaf = 2 |
| MLP | one hidden layer of 32 or 64 units, alpha in {0.1, 1, 10, 100}, standardised target |

One model for both directions. Ridge, PLS and SVR are within one standard error of the best model in both
directions (standard error of the MAE over the folds). We keep the simplest of them, Ridge, with the
one-standard-error rule (Hastie et al., 2009, sec. 7.10) and the simplicity order Ridge, PLS, SVR, MLP,
random forest. The final models use alpha = 31.6 in both directions.

## Main results

Static data, 2-6 cm, MAE per frame, leave-one-level-out:

| model | bending up (cm) | bending down (cm) |
| --- | --- | --- |
| Dummy (mean) | 1.500 | 1.500 |
| RMS(dV) + linear | 1.521 | 1.515 |
| Ridge (final model) | 0.423 | 0.223 |
| PLS | 0.435 | 0.221 |
| SVR (RBF) | 0.429 | 0.225 |
| Random forest | 0.916 | 0.833 |
| MLP | 0.489 | 0.380 |

- Ridge has R2 = 0.86 (up) and 0.96 (down). Averaging 10 consecutive frames brings the error to 0.29 and 0.10 cm.
- Choosing the model family inside the nested CV gives 0.435 and 0.221 cm (mean 0.328 cm), so one Ridge
  for both directions is at least as good (mean 0.323 cm).
- None of the extra attempts (`improvements.py`) beats Ridge by more than 2%; XGBoost and the CNN are clearly worse.
- On the full 0-6 cm range the same Ridge has 0.57 and 0.36 cm; most of the extra error comes from the
  0 and 1 cm levels.
- On the continuous recordings (one cycle left out), Ridge has a MAE of 33-34 deg. One Ridge per branch (angle
  increasing or decreasing) brings it to 24-25 deg, about 27% less, so hysteresis is an important part of the error.
- The cycles of a recording are almost identical, so this is optimistic. Training on one recording and testing on
  another gives 52 deg on average, and 38 deg with one Ridge per branch (better in all 6 pairs).

## Pre-trained models

`models/bending_up_ridge.joblib` and `models/bending_down_ridge.joblib` are scikit-learn pipelines
(StandardScaler + Ridge) trained on 2-6 cm. They take dV on the 208 useful channels, in the original channel order.

```python
import joblib
from helpers import load_static_data, select_for_models

x, y, _ = select_for_models(load_static_data(), "up")
model = joblib.load("models/bending_up_ridge.joblib")
print(model.predict(x[:5]))  # tendon displacement in cm
```

## Notes

- The drift correction of the continuous recordings uses the 0 deg rest at the end of each cycle, so it is
  not causal and the angle errors on those recordings are optimistic for real-time use.
- The static data come from a single session per direction.
- The CNN uses PyTorch and its numbers can change slightly with the hardware and the number of threads.
  Everything else is deterministic (seed 42).

## Libraries

- NumPy (Harris et al., 2020), pandas (McKinney, 2010), SciPy (Virtanen et al., 2020), Matplotlib (Hunter, 2007)
- scikit-learn (Pedregosa et al., 2011), for every model except the two below
- XGBoost (Chen and Guestrin, 2016), in `improvements.py`
- PyTorch (Paszke et al., 2019), for the CNN in `cnn.py`
- joblib, to save the models

Hastie, T., Tibshirani, R. and Friedman, J. (2009). The Elements of Statistical Learning, 2nd ed. Springer.
