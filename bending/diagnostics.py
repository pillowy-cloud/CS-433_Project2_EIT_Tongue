"""Over/underfitting diagnostics on 2-6 cm: Ridge validation curve and learning curves."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import helpers
from helpers import colors, load_static_data, save_figure, save_table, select_for_models

names = helpers.direction_names


def validation_curve(data):
    """Training and held-out-level error of Ridge for a wide range of alphas. Returns the best alpha per direction."""
    alphas = np.logspace(-2, 5, 15)
    best_alpha, rows = {}, []
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True, constrained_layout=True)
    for ax, d in zip(axes, helpers.static_folders):
        x, y, meta = select_for_models(data, d)
        train_mae, val_mae = [], []
        for alpha in alphas:
            e_tr, e_va = [], []
            for train, test in LeaveOneGroupOut().split(x, y, meta.level_cm.values):
                model = make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(x[train], y[train])
                e_tr.append(mean_absolute_error(y[train], model.predict(x[train])))
                e_va.append(mean_absolute_error(y[test], model.predict(x[test])))
            train_mae.append(np.mean(e_tr))
            val_mae.append(np.mean(e_va))
        i = int(np.argmin(val_mae))
        best_alpha[d] = alphas[i]
        rows.append({"direction": names[d], "best_alpha": alphas[i], "train_mae": train_mae[i],
                     "validation_mae": val_mae[i], "validation_mae_alpha_0.01": val_mae[0]})
        ax.plot(alphas, train_mae, "-o", ms=4, label="training error")
        ax.plot(alphas, val_mae, "-o", ms=4, label="validation error (held-out level)")
        ax.axvline(alphas[i], ls="--", color="grey")
        ax.set_xscale("log")
        ax.set(xlabel="Ridge regularisation alpha", ylabel="MAE (cm)", title=names[d], ylim=(0, None))
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    save_figure(fig, "validation_curve")
    save_table(pd.DataFrame(rows).set_index("direction"), "validation_curve")
    return best_alpha


def learning_curves(data, best_alpha):
    """Error on a held-out interior level when training on more levels or on more frames per level."""
    rng = np.random.default_rng(helpers.seed)
    n_frames = [5, 10, 25, 50, 100]
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True, constrained_layout=True)
    for d in helpers.static_folders:
        x, y, _ = select_for_models(data, d)
        levels = np.unique(y)
        interior = levels[1:-1]
        n_levels = list(range(2, len(levels)))
        model = make_pipeline(StandardScaler(), Ridge(alpha=best_alpha[d]))

        errors_k = []
        for k in n_levels:
            e = []
            for level in interior:
                others = levels[levels != level]
                for _ in range(20):
                    subset = rng.choice(others, k, replace=False)
                    if not subset.min() < level < subset.max():
                        continue
                    sel = np.isin(y, subset)
                    fitted = clone(model).fit(x[sel], y[sel])
                    e.append(mean_absolute_error(y[y == level], fitted.predict(x[y == level])))
            errors_k.append(np.mean(e))

        errors_n = []
        for n in n_frames:
            e = []
            for level in interior:
                for _ in range(10):
                    sel = np.zeros(len(y), dtype=bool)
                    for other in levels[levels != level]:
                        sel[rng.choice(np.where(y == other)[0], n, replace=False)] = True
                    fitted = clone(model).fit(x[sel], y[sel])
                    e.append(mean_absolute_error(y[y == level], fitted.predict(x[y == level])))
            errors_n.append(np.mean(e))

        axes[0].plot(n_levels, errors_k, "-o", color=colors[d], label=names[d])
        axes[1].plot(n_frames, errors_n, "-o", color=colors[d], label=names[d])
        rows += [{"direction": names[d], "curve": "training levels", "size": k, "mae": e}
                 for k, e in zip(n_levels, errors_k)]
        rows += [{"direction": names[d], "curve": "frames per level", "size": n, "mae": e}
                 for n, e in zip(n_frames, errors_n)]

    axes[0].set(xlabel="Number of training levels", ylabel="MAE on a held-out interior level (cm)",
                title="More tendon positions", xticks=n_levels, ylim=(0, None))
    axes[1].set(xlabel="Frames per training level", title="More frames of the same positions", xscale="log")
    axes[1].set_xticks(n_frames, n_frames)
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend()
    save_figure(fig, "learning_curves")
    save_table(pd.DataFrame(rows).set_index(["direction", "curve", "size"]), "learning_curves")


def main():
    data = load_static_data()
    best_alpha = validation_curve(data)
    learning_curves(data, best_alpha)


if __name__ == "__main__":
    main()
