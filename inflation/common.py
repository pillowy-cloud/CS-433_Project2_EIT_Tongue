import glob
import os
import re

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DATA = "../data/MLdata-20261121/04-inflation"
BEND = "../data/MLdata-20261121/05-inflation-bending"
RIDGE_ALPHAS = np.logspace(-2, 4, 13)


def parse_numbers(text):
    """Turn '0.1, 0.2, 0.3,' into an array."""
    return np.array([float(t) for t in text.strip().strip(",").split(",")])


def load_inflation(folder):
    """Return frames x (n x 256), pressure y, repetition and the baseline of each frame."""
    x, y, rep, base = [], [], [], []
    files = sorted(glob.glob(os.path.join(folder, "*-*.txt")))
    for path in files:
        match = re.match(r"(\d+)-(\d+)\.txt$", os.path.basename(path))
        if match is None:
            continue
        r, pressure = int(match.group(1)), int(match.group(2))
        baseline = None
        with open(path) as f:
            for line in f:
                if line.startswith("# BASELINE"):
                    baseline = parse_numbers(line.split("):", 1)[1])
                if line.startswith("#") or not line.strip():
                    continue
                # columns 0 and 1 are mean_diff and median_diff, not used
                x.append(parse_numbers(line.split("\t")[2]))
                y.append(pressure)
                rep.append(r)
                base.append(baseline)
    if not x:
        raise FileNotFoundError(f"No files like 1-00.txt found in {folder}")
    return np.array(x), np.array(y, float), np.array(rep), np.array(base)


def channel_names(useful):
    """Injection pair, measurement pair (1-16) and their offset for each useful column."""
    idx = np.flatnonzero(useful)
    inj, meas = idx // 16, idx % 16
    offset = (meas - inj) % 16
    return inj + 1, meas + 1, offset


def scores(true, pred):
    rmse = np.sqrt(np.mean((pred - true) ** 2))
    mae = np.mean(np.abs(pred - true))
    r2 = 1 - np.sum((pred - true) ** 2) / np.sum((true - true.mean()) ** 2)
    return rmse, mae, r2


def per_rep_rmse(y, pred, rep):
    return [scores(y[rep == r], pred[rep == r])[0] for r in np.unique(rep)]


def scaled(model):
    return Pipeline([("scale", StandardScaler()), ("model", model)])


def tuned(model, grid):
    """Tune the hyperparameters with an inner split over the training repetitions."""
    if not grid:
        return model
    return GridSearchCV(model, grid, cv=GroupKFold(n_splits=2),
                        scoring="neg_root_mean_squared_error", n_jobs=-1)


def loro(make_model, x, y, rep):
    """Leave-one-repetition-out predictions for every frame, clipped to 0-25 kPa."""
    pred = np.zeros_like(y)
    for r in np.unique(rep):
        train, test = rep != r, rep == r
        model = make_model()
        if isinstance(model, GridSearchCV):
            model.fit(x[train], y[train], groups=rep[train])
        else:
            model.fit(x[train], y[train])
        pred[test] = np.clip(np.ravel(model.predict(x[test])), 0, 25)
    return pred


def plot_true_vs_pred(y, pred, rep, title, path):
    plt.figure(figsize=(5, 5))
    for r in np.unique(rep):
        jitter = np.random.default_rng(int(r)).uniform(-0.6, 0.6, (rep == r).sum())
        plt.scatter(y[rep == r] + jitter, pred[rep == r], s=6, alpha=0.4,
                    label=f"held-out repetition {r}")
    plt.plot([0, 25], [0, 25], "k--", label="perfect prediction")
    plt.xlabel("true pressure (kPa)")
    plt.ylabel("predicted pressure (kPa)")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
