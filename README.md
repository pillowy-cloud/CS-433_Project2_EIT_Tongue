# Data-driven proprioception of a soft robotic tongue (EIT)

CS-433 Machine Learning – Project 2 (ML for Science), in collaboration with the **CREATE lab** (EPFL).

## Overview
A soft robotic tongue is covered with a hydrogel electrical skin read out by **electrical impedance
tomography (EIT)**: each frame contains 256 voltage measurements (16 current injections × 16
measurement pairs). We use machine learning to let the robot "feel" its own shape:

- **Task 1 – gesture classification:** recognise 8 gestures (rest, bending up/down/left/right,
  inflate left/right/both).
- **Task 2 – quantitative regression:** predict the tendon distance for bending up and down
  (0–6 cm) and the inflation pressure (0–25 kPa).

## Installation
Tested with **Python 3.13**, numpy 2.5.3, scikit-learn 1.9.1, matplotlib 3.11.2 (any Python ≥ 3.10 with
the versions in `requirements.txt` should work).
```bash
git clone https://github.com/pillowy-cloud/CS-433_Project2_EIT_Tongue.git
cd CS-433_Project2_EIT_Tongue
pip install -r requirements.txt
```
Then unzip the data: `cd data && unzip MLdata-20261121.zip` (see [`data/README.md`](data/README.md)).

> **Note (classification part):** the scripts in `classification/` were tested with Python 3.13, numpy 2.5.3,
> pandas 3.0.5, scikit-learn 1.9.1 and matplotlib 3.11.2 (they also need **pandas**).

> **Note (inflation part):** the scripts in `inflation/` were tested with Python 3.11.5, numpy 1.24.3,
> scipy 1.11.1, scikit-learn 1.3.0 and matplotlib 3.7.2 (pinned in `inflation/requirements.txt`).
> They also need **scipy**. Each part keeps the versions it was developed with. The main scripts also run
> with newer versions (Python 3.12, numpy 2.5.5, scikit-learn 1.10.0), and the main results do not change.
> To install the exact versions of one part, use the numbers in these notes.

> **Note (bending part):** the scripts in `bending/` were tested with Python 3.12, numpy 1.26.4, pandas 2.2.2,
> scipy 1.13.1, scikit-learn 1.8.0, matplotlib 3.8.4, xgboost 2.1.3 and torch 2.10.0.
> Besides the packages above they need pandas, joblib, xgboost and torch.


## Usage
```bash
python run.py                       # reproduce all results  -> results/*.json
python run.py --task classification # or bending / inflation
python -m src.data_loader           # check that the data loads correctly
```

### Classification (task 1) – full analysis
The detailed classification experiments are in their own folder, see [`classification/README.md`](classification/README.md).
Run them from inside that folder (outputs go to `classification/results/`):
```bash
cd classification
python run_all.py              # all classification analyses       (~1 min)
python compare_models.py       # model comparison and final model choice (~40 s)
```
By default they read the data from `../data/MLdata-20261121/`.

### Inflation (task 2) – full analysis
The detailed inflation experiments are in their own folder, see [`inflation/README.md`](inflation/README.md).
Run them from inside that folder (each script is independent, outputs go to `inflation/results/`):
```bash
cd inflation
python baseline_models.py          # mean, Ridge, PLS, random forest            (~10 s)
python compare_models.py           # 9 models, input choices, frame averaging   (~1-2 min)
python tune_neural_network.py      # MLP hyperparameter grid, noise augmentation (~3 min)
python select_channels.py          # how many / which channels are needed       (~1-2 min)
python check_linearity.py          # is voltage vs pressure a straight line?    (~10 s)
python prediction_uncertainty.py   # error bars + "unfamiliar input" alarm      (~2 min)
```
By default they read the data from `../data/MLdata-20261121/` (use `--data` / `--bend` to change it).

### Bending (task 2) – full analysis
The detailed bending experiments are in their own folder, see [`bending/README.md`](bending/README.md).
Run them from inside that folder (outputs go to `bending/results/`, trained models to `bending/models/`):
```bash
cd bending
python run_all.py              # all bending analyses             (~11 min)
python run_all.py --skip-cnn   # same without the CNN             (~7 min)
python compare_models.py       # model comparison and final model choice (~40 s)
```
By default they read the data from `../data/MLdata-20261121/`.



## Project structure
| Path | Content |
|---|---|
| `run.py` | Reproduces every reported result (one function per task). |
| `src/data_loader.py` | Reads the raw files into an `EITDataset` (frames, targets, recording id, time index, baseline, metadata). |
| `src/preprocessing.py` | Removal of the 48 always-zero channels, baseline correction, optional temporal smoothing, 16×16 reshaping, scaler pipeline. |
| `src/splits.py` | Leakage-free splits: temporal hold-out, temporal block CV, leave-one-group-out. |
| `classification/` | Gesture classification (task 1): data loading through `src/` (`helpers.py`), model definitions (`models.py`), model comparison with temporal CV and final model choice, learning curve, channel selection. See [`classification/README.md`](classification/README.md). |
| `inflation/` | Inflation pressure regression (task 2): shared code (`common.py`), final model (`baseline_models.py`, Ridge), model comparison, neural network tuning, channel selection, linearity check, prediction uncertainty. See [`inflation/README.md`](inflation/README.md). |
| `bending/` | Bending regression (task 2): data loading (`helpers.py`), cross-validation and model choice (`evaluation.py`), model comparison, final Ridge model, sensor characterisation, linearity check, hysteresis and repeatability of the continuous recordings. See [`bending/README.md`](bending/README.md). |
| `results/` | Final scores written by `run.py` (the figures and tables of each part are in its own `results/` folder). |

## Dataset
Recorded by the CREATE lab on 2026-11-21 (`MLdata-20261121`). Each file is one continuous recording
of 100 frames.

| Folder | Files | Target | Notes |
|---|---|---|---|
| `01-classification` | 8 (one per gesture) | gesture 0–7 | raw frames only |
| `02-bending-up-angle` | 8 | distance 0–6 cm (1 cm steps) | `00.txt` = back to 0 cm **after** the 6 cm step (hysteresis) |
| `03-bending-down-angle` | 8 | distance 0–6 cm | same as above |
| `04-inflation` | 18 = 3 repetitions × 6 | pressure 0–25 kPa (5 kPa steps) | one baseline per repetition |
| `05-inflation-bending` | 2 recordings (`4cm+10kPa`, `6cm+15kPa`) | pressure (`pressure.csv`) | tongue bent **and** inflated at the same time, recorded on 2026-12-08; only used to test the uncertainty / "unfamiliar input" alarm, never for training |
| `06-hysteresis` | 3 continuous recordings | motor angle (`motor.csv`) | motor goes from -270 to +270 deg and back in 45 or 90 deg steps, recorded on 2026-12-09; used by `bending/` for drift and hysteresis |
| `07-repeatability` | 1 continuous recording, 20 cycles | motor angle and pressure | bend to 270 deg, inflate, vent, return to 0 deg; used by `bending/` for repeatability |

Task 2 files start with two `#` header lines (column names and a **baseline**: mean of 100 rest
frames), and every line starts with `mean_diff` and `median_diff` before the 256 values. These two
summary values are not used as features.

### Preprocessing steps
1. **Remove the 48 channels that are always 0** (the measurement pairs that touch the injecting
   electrodes) → 208 features. The loader checks that the zero pattern is the expected one.
2. **Baseline correction (task 2):** `V − V_baseline` (or relative `(V − V_baseline)/V_baseline`),
   using the baseline of the frame's own recording.
3. *(optional)* **Causal moving average** over the previous frames of the same recording.
4. **Standardisation** (zero mean, unit variance per channel), fitted **on the training split only**
   inside an sklearn pipeline.

*Inflation exception:* for the inflation pressure the final model uses the **raw 208 voltages,
only standardised** (steps 1 and 4). Baseline subtraction (step 2) and PCA made the error worse
(RMSE 1.40 and 1.09 kPa instead of 0.87 kPa in `compare_models.py`).
Predictions are clipped to the physical range 0–25 kPa.

### Evaluation and data leakage
Every class / target value comes from one or a few recordings, so a random frame-level split would put frames of
every recording in both train and test and give an optimistic score. We use:

- **Task 1:** temporal splits – the last 20 % of every recording is a held-out test set used once;
  models are tuned with a 5-fold temporal block CV on the remaining frames (each fold tests on one
  time block of every recording, with a gap of 5 frames removed around it). The final model is chosen
  with the one-standard-error rule, as for bending.
- **Task 2 bending:** leave-one-distance-out (each distance is predicted by a model that never saw it), with
  the Ridge regularisation chosen by an inner leave-one-distance-out (nested CV). Below 2 cm the sensor cannot
  separate the distances (detection limit 2 cm with 10-frame means), so the models use 2–6 cm only. On the continuous
  recordings we leave one cycle out, and we also train on one recording and test on another.
- **Task 2 inflation:** leave-one-repetition-out (a full unseen session with its own baseline).
  Hyperparameters are tuned on the training repetitions only (nested CV).

Metrics: accuracy and macro-F1 (task 1); RMSE and MAE in cm or kPa (task 2).

## Results
| Task | Model | Evaluation | Score |
|---|---|---|---|
| Gestures | LDA with shrinkage (final model) | held-out last 20 % of each recording (5-fold temporal CV on the rest) | accuracy 1.000 (CV 1.000 ± 0.000) |
| Bending up | Ridge (final model) | leave-one-distance-out, 2–6 cm | MAE 0.42 cm, RMSE 0.52 cm, R² 0.86 |
| Bending down | Ridge (final model) | leave-one-distance-out, 2–6 cm | MAE 0.22 cm, RMSE 0.28 cm, R² 0.96 |
| Inflation | Ridge (final model) | leave-one-repetition-out | RMSE 0.86 kPa, MAE 0.63 kPa, R² 0.99 |

**Classification – main findings** (details in [`classification/README.md`](classification/README.md)):
- The 8 gestures are easy to separate: every model except k-NN is above 98 % accuracy. **LDA** (with Ledoit-Wolf
  shrinkage) makes no error, in the temporal CV, on the held-out frames, and 99.7 % when trained on frames 0-39
  and tested on frames 60-99. k-NN (82 %) suffers from giving the noisy channels as much weight as the useful ones.
- About 10 training frames per gesture are enough for 98 % accuracy.
- 32 of the 208 channels (the ones next to the injection pair) already give 99 % accuracy.
- Each gesture is a single recording, so these scores do not tell how the model would do on a new session.

**Inflation – main findings** (details in [`inflation/README.md`](inflation/README.md)):
- Ridge (0.86 kPa) beats PLS (0.97) and random forest (1.21). A tuned neural network (MLP) gets
  0.84 kPa, but we keep **Ridge**: it is simpler and the voltage–pressure response is almost linear.
- Averaging the prediction over 5 frames lowers the error to 0.59 kPa.
- About **20 of the 208 channels** (next to electrodes 6–9) are enough for 0.95 kPa.
- Model ensembles give confidence intervals, and an "unfamiliar input" alarm flags frames that do
  not look like the training data; both were tested on the bent + inflated recordings
  (`05-inflation-bending`).

**Bending – main findings** (details in [`bending/README.md`](bending/README.md)):
- Ridge, PLS and SVR are within one standard error of each other in both directions; we keep **Ridge** for
  both directions (one-standard-error rule). The MLP is 1.2–1.7 times worse and the
  random forest 2–4 times worse.
- Averaging the prediction over 10 frames lowers the error to 0.29 cm (up) and 0.10 cm (down).
- Most responsive channels change linearly with the tendon displacement above 2 cm (median R² 0.95–0.96),
  which explains why a linear model is enough.
- On the continuous recordings, hysteresis is an important part of the error: one Ridge per motor direction
  lowers the angle error from 33–34° to 24–25° (from 52° to 38° when testing on a different recording).

## External libraries
- NumPy – Harris et al., *Array programming with NumPy*, Nature 585, 2020.
- SciPy – Virtanen et al., *SciPy 1.0: fundamental algorithms for scientific computing in Python*, Nature Methods 17, 2020.
- scikit-learn – Pedregosa et al., *Scikit-learn: Machine Learning in Python*, JMLR 12, 2011.
- Matplotlib – Hunter, *Matplotlib: A 2D graphics environment*, Computing in Science & Engineering 9, 2007.
- pandas – McKinney, *Data structures for statistical computing in Python*, Proc. SciPy, 2010.
- XGBoost – Chen and Guestrin, *XGBoost: A scalable tree boosting system*, KDD 2016.
- PyTorch – Paszke et al., *PyTorch: An imperative style, high-performance deep learning library*, NeurIPS 2019.
- joblib – used to save the trained models.

## Use of AI tools
An AI assistant (Claude, Anthropic) was used to help write the data loading, preprocessing and
evaluation code, the classification, bending & inflation analysis code and this README. All code was reviewed and run by the team;
details are given in the appendix of the report.

## Contributors
- Anna-Miruna Bally (326934) – gesture classification (`classification/`), data loader & preprocessing (`src/`), repository
- Luis Campos  (414941) – bending regression (`bending/`)
- Maria Travaglio Ramirez (328358) – inflation regression (`inflation/`)
