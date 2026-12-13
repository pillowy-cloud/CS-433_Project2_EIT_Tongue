"""Model comparison with leave-one-level-out on 2-6 cm, choice of one common model and its error analysis."""

import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GridSearchCV, KFold, LeaveOneGroupOut, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

import helpers
from evaluation import (block_average, fold_errors, one_standard_error_choice, predict_leave_one_group_out,
                        regression_metrics)
from helpers import colors, load_static_data, save_figure, save_predictions, save_table, select_for_models
from models import compared_models, ridge_model, simplicity_order

names = helpers.direction_names


def random_split_vs_lolo(data):
    """Show how much a random frame split underestimates the error compared to leaving a level out."""
    rows = []
    for d in helpers.static_folders:
        x, y, meta = select_for_models(data, d)
        model, grid = ridge_model()
        x_tr, x_te, y_tr, y_te = train_test_split(x, y, test_size=0.2, random_state=helpers.seed, stratify=y)
        search = GridSearchCV(model, grid, cv=KFold(5, shuffle=True, random_state=helpers.seed),
                              scoring="neg_mean_absolute_error").fit(x_tr, y_tr)
        p = predict_leave_one_group_out(model, grid, x, y, meta.level_cm.values)
        rows.append({"direction": names[d], "mae_random_split": mean_absolute_error(y_te, search.predict(x_te)),
                     "mae_leave_one_level_out": mean_absolute_error(y, p)})
    save_table(pd.DataFrame(rows).set_index("direction"), "random_split_vs_lolo")


def compare(data):
    """Leave-one-level-out predictions and metrics of every model."""
    predictions, rows = {}, []
    for d in helpers.static_folders:
        x, y, meta = select_for_models(data, d)
        predictions[d] = {"y": y, "file": meta.file.values}
        for name, (model, grid) in compared_models().items():
            start = time.time()
            p = predict_leave_one_group_out(model, grid, x, y, meta.level_cm.values)
            predictions[d][name] = p
            pb, yb = block_average(p, y, meta.file.values, 10)
            rows.append({"direction": names[d], "model": name, **regression_metrics(y, p),
                         "mae_avg10": mean_absolute_error(yb, pb), "time_s": time.time() - start})
        print(f"{names[d]} done")
    results = pd.DataFrame(rows)
    save_table(results.set_index(["direction", "model"]), "model_comparison")

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharex=True, constrained_layout=True)
    order = list(compared_models())[::-1]
    for ax, d in zip(axes, helpers.static_folders):
        r = results[results.direction == names[d]].set_index("model").loc[order]
        ax.barh(order, r.mae, color=colors[d])
        for i, v in enumerate(r.mae):
            ax.text(v + 0.02, i, f"{v:.2f}", va="center", fontsize=8)
        ax.set(title=names[d], xlabel="MAE per frame (cm)", xlim=(0, 1.15 * results.mae.max()))
        if d == "down":
            ax.set_yticklabels([])
    save_figure(fig, "model_comparison")
    return predictions, results


def predicted_vs_true(predictions, results, model):
    """Predicted vs true displacement and bias per level for the common model."""
    rng = np.random.default_rng(helpers.seed)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), constrained_layout=True)
    bias = {}
    for ax, d in zip(axes, helpers.static_folders):
        y, p = predictions[d]["y"], predictions[d][model]
        levels = np.unique(y)
        line = [levels.min() - 0.5, levels.max() + 0.5]
        ax.plot(line, line, "k--", lw=1, label="ideal")
        ax.scatter(y + rng.uniform(-0.15, 0.15, len(y)), p, s=5, alpha=0.3, color=colors[d], label="single frame")
        ax.errorbar(levels, [p[y == v].mean() for v in levels], yerr=[p[y == v].std() for v in levels],
                    fmt="s", color="k", capsize=3, label="mean +/- std per level")
        r = results[(results.direction == names[d]) & (results.model == model)].iloc[0]
        ax.set(xlabel="True tendon displacement (cm)", ylabel="Predicted displacement (cm)",
               title=f"{names[d]}, {model} (MAE {r.mae:.2f} cm, R2 {r.r2:.2f})")
        ax.grid(alpha=0.3)
        ax.legend(loc="upper left", fontsize=8)
        error = pd.DataFrame({"level_cm": y, "abs_error": np.abs(p - y), "bias": p - y})
        bias[names[d]] = error.groupby("level_cm").mean()
    save_figure(fig, "predicted_vs_true")
    save_table(pd.concat(bias, axis=1), "error_per_level")


def frame_averaging(predictions, model):
    """Error as a function of the number of consecutive frames averaged."""
    ks = [1, 2, 5, 10, 20, 50]
    table = {}
    fig, ax = plt.subplots(figsize=(6, 4))
    for d in helpers.static_folders:
        y, p = predictions[d]["y"], predictions[d][model]
        errors = []
        for k in ks:
            pb, yb = block_average(p, y, predictions[d]["file"], k)
            errors.append(mean_absolute_error(yb, pb))
        table[names[d]] = errors
        ax.plot(ks, errors, "-o", color=colors[d], label=names[d])
    ax.set_xscale("log")
    ax.set_xticks(ks, ks)
    ax.set(xlabel="Frames averaged", ylabel="MAE (cm)", title=f"Error vs temporal averaging ({model})", ylim=(0, None))
    ax.grid(alpha=0.3)
    ax.legend()
    save_figure(fig, "frame_averaging")
    save_table(pd.DataFrame(table, index=pd.Index(ks, name="frames_averaged")), "frame_averaging")


def honest_joint_selection(data, predictions, common):
    """Nested CV where the model family itself is chosen inside each fold, compared with the common model."""
    pipe = Pipeline([("scale", StandardScaler()), ("model", Ridge())])
    grid = [
        {"model": [Ridge()], "model__alpha": helpers.ridge_alphas},
        {"model": [PLSRegression(scale=False)], "model__n_components": [1, 2, 3, 5, 8, 12]},
        {"model": [SVR()], "model__C": [1, 10, 100], "model__gamma": [1e-4, 1e-3, "scale"]},
    ]
    rows, honest = [], {}
    for d in helpers.static_folders:
        x, y, meta = select_for_models(data, d)
        g = meta.level_cm.values
        p, chosen = np.empty(len(y)), []
        for train, test in LeaveOneGroupOut().split(x, y, g):
            search = GridSearchCV(pipe, grid, cv=LeaveOneGroupOut(), scoring="neg_mean_absolute_error", n_jobs=-1)
            search.fit(x[train], y[train], groups=g[train])
            p[test] = np.ravel(search.predict(x[test]))
            chosen.append(type(search.best_params_["model"]).__name__)
        honest[d] = p
        rows.append({"direction": names[d], "honest_joint_mae": mean_absolute_error(y, p),
                     "chosen_in_folds": ", ".join(f"{n} x{chosen.count(n)}" for n in sorted(set(chosen))),
                     "common_model": common,
                     "common_model_mae": mean_absolute_error(y, predictions[d][common])})
    save_table(pd.DataFrame(rows).set_index("direction"), "honest_joint_selection")
    mean_joint = np.mean([mean_absolute_error(predictions[d]["y"], honest[d]) for d in helpers.static_folders])
    mean_common = np.mean([mean_absolute_error(predictions[d]["y"], predictions[d][common])
                           for d in helpers.static_folders])
    print(f"mean of both directions: per-direction choice {mean_joint:.3f} cm, common model {mean_common:.3f} cm")

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True, constrained_layout=True)
    for ax, d in zip(axes, helpers.static_folders):
        y = predictions[d]["y"]
        levels = np.unique(y)
        for name in ["Ridge", "PLS", "SVR (RBF)"]:
            e = fold_errors(y, predictions[d][name])
            ax.plot(levels, e, "-o", label=f"{name} (mean {e.mean():.2f} +/- {e.std():.2f})")
        ax.set(xlabel="Held-out level (cm)", ylabel="MAE in that fold (cm)", title=names[d], ylim=(0, None))
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        ridge, svr = fold_errors(y, predictions[d]["Ridge"]), fold_errors(y, predictions[d]["SVR (RBF)"])
        print(f"{names[d]}: SVR beats Ridge in {(svr < ridge).sum()} of {len(levels)} folds, "
              f"mean difference {np.mean(svr - ridge):+.3f} cm (std {np.std(svr - ridge):.3f})")
    save_figure(fig, "fold_errors")


def main():
    data = load_static_data()
    print(f"models use the levels from {helpers.min_level_cm:g} to 6 cm")
    random_split_vs_lolo(data)
    predictions, results = compare(data)
    save_predictions(predictions)

    common, table = one_standard_error_choice(predictions, simplicity_order)
    save_table(table.set_index(["direction", "model"]), "one_standard_error_rule")
    print(f"\ncommon model for both directions: {common}")

    predicted_vs_true(predictions, results, common)
    frame_averaging(predictions, common)
    honest_joint_selection(data, predictions, common)


if __name__ == "__main__":
    main()
