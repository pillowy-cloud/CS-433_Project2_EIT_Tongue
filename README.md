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
git clone <repo-url>
cd <repo>
pip install -r requirements.txt
```
Then put the data in `data/` (see [`data/README.md`](data/README.md)).

## Usage
```bash
python run.py                       # reproduce all results  -> results/*.json
python run.py --task classification # or bending / inflation
python scripts/explore_data.py      # exploration figures     -> figures/
python -m src.data_loader           # check that the data loads correctly
```

## Project structure
| Path | Content |
|---|---|
| `run.py` | Reproduces every reported result (one function per task). |
| `src/data_loader.py` | Reads the raw files into an `EITDataset` (frames, targets, recording id, time index, baseline, metadata). |
| `src/preprocessing.py` | Removal of the 48 always-zero channels, baseline correction, optional temporal smoothing, 16×16 reshaping, scaler pipeline. |
| `src/splits.py` | Leakage-free splits: temporal hold-out, temporal block CV, leave-one-group-out. |
| `scripts/explore_data.py` | Exploration figures used in the report. |
| `figures/`, `results/` | Generated outputs. |

## Dataset
Recorded by the CREATE lab on 2026-11-21 (`MLdata-20261121`). Each file is one continuous recording
of 100 frames.

| Folder | Files | Target | Notes |
|---|---|---|---|
| `01-classification` | 8 (one per gesture) | gesture 0–7 | raw frames only |
| `02-bending-up-angle` | 8 | distance 0–6 cm (1 cm steps) | `00.txt` = back to 0 cm **after** the 6 cm step (hysteresis) |
| `03-bending-down-angle` | 8 | distance 0–6 cm | same as above |
| `04-inflation` | 18 = 3 repetitions × 6 | pressure 0–25 kPa (5 kPa steps) | one baseline per repetition |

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

### Evaluation and data leakage
Consecutive frames are almost identical and every class / target value is a single recording, so a
random frame-level split would leak information between train and test. We use:

- **Task 1:** temporal splits – the test set is a time block of every recording, with a gap of 5
  frames removed from training around it (5-fold temporal block CV for model selection, last 20 %
  as hold-out).
- **Task 2 bending:** temporal block CV, and leave-one-distance-out (can the model interpolate a
  distance it never saw?).
- **Task 2 inflation:** leave-one-repetition-out (a full unseen session with its own baseline).

Metrics: accuracy and macro-F1 (task 1); RMSE and MAE in cm or kPa (task 2).

## Results
*Baselines (to be replaced by the final models):*

| Task | Model | Evaluation | Score |
|---|---|---|---|
| Gestures | Logistic regression | 5-fold temporal CV | accuracy 0.989 ± 0.006 |
| Bending up | Ridge | 5-fold temporal CV | RMSE 0.61 cm |
| Bending down | Ridge | 5-fold temporal CV | RMSE 0.40 cm |
| Inflation | Ridge | leave-one-repetition-out | RMSE 1.46 kPa |

## External libraries
- NumPy – Harris et al., *Array programming with NumPy*, Nature 585, 2020.
- scikit-learn – Pedregosa et al., *Scikit-learn: Machine Learning in Python*, JMLR 12, 2011.
- Matplotlib – Hunter, *Matplotlib: A 2D graphics environment*, Computing in Science & Engineering 9, 2007.

## Use of AI tools
An AI assistant (Claude, Anthropic) was used to help write the data loading, preprocessing and
evaluation code and this README. All code was reviewed and run by the team; details are given in
the appendix of the report.

## Contributors
- Anna – gesture classification, data loader & preprocessing, repository
- TODO – bending regression
- TODO – inflation regression
