"""Attempts to improve on Ridge: denoising, non-linear models, ensembles and a small CNN.

Run compare_models.py first (the Ridge, PLS and SVR predictions are reused).
Use --skip-cnn to skip the CNN (about 10 minutes on a laptop CPU).
"""

import subprocess
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import LeaveOneGroupOut

import helpers
from evaluation import block_average, predict_leave_one_group_out
from helpers import load_predictions, load_static_data, save_table, select_for_models
from models import improvement_attempts, predict_with_averaged_training, ridge_model

names = helpers.direction_names


def run_attempts(data, predictions):
    """Leave-one-level-out error of every attempt, relative to Ridge."""
    rows = []
    for d in helpers.static_folders:
        x, y, meta = select_for_models(data, d)
        groups, files = meta.level_cm.values, meta.file.values
        reference = mean_absolute_error(y, predictions[d]["Ridge"])
        attempts = {"Ridge (reference)": predictions[d]["Ridge"]}
        for name, (model, grid) in improvement_attempts().items():
            attempts[name] = predict_leave_one_group_out(model, grid, x, y, groups)
        attempts["Ridge trained on 5-frame averages"] = predict_with_averaged_training(
            *ridge_model(), x, y, groups, files, 5)
        attempts["Ensemble Ridge + PLS + SVR"] = np.mean(
            [predictions[d][n] for n in ["Ridge", "PLS", "SVR (RBF)"]], axis=0)
        for name, p in attempts.items():
            mae = mean_absolute_error(y, p)
            pb, yb = block_average(p, y, files, 10)
            rows.append({"direction": names[d], "attempt": name, "mae": mae, "mae_avg10": mean_absolute_error(yb, pb),
                         "change_vs_ridge_pct": 100 * (mae - reference) / reference})
        print(f"{names[d]} done")
    save_table(pd.DataFrame(rows).set_index(["direction", "attempt"]), "improvement_attempts")


def run_cnn(data, predictions):
    """Leave-one-level-out error of the CNN, averaged over three seeds."""
    import torch  # imported here because torch and xgboost can crash when loaded together on a Mac
    from cnn import train_and_predict
    torch.set_num_threads(8)
    rows = []
    for d in helpers.static_folders:
        x, y, meta = select_for_models(data, d)
        start = time.time()
        per_seed = []
        for seed in (0, 1, 2):
            p = np.empty(len(y))
            for train, test in LeaveOneGroupOut().split(x, y, meta.level_cm.values):
                p[test] = train_and_predict(x[train], y[train], x[test], data["useful"], seed)
            per_seed.append(p)
        rows.append({"direction": names[d],
                     **{f"cnn_mae_seed_{s}": mean_absolute_error(y, p) for s, p in enumerate(per_seed)},
                     "cnn_mae_seed_mean": mean_absolute_error(y, np.mean(per_seed, axis=0)),
                     "ridge_mae": mean_absolute_error(y, predictions[d]["Ridge"]),
                     "time_s": time.time() - start})
    save_table(pd.DataFrame(rows).set_index("direction"), "cnn")


def main():
    data = load_static_data()
    predictions = load_predictions()
    if "--only-cnn" in sys.argv:
        run_cnn(data, predictions)
        return
    run_attempts(data, predictions)
    if "--skip-cnn" not in sys.argv:
        # the CNN runs in its own process because torch and xgboost can crash when loaded together on a Mac
        subprocess.run([sys.executable, __file__, "--only-cnn"], check=True)

if __name__ == "__main__":
    main()
