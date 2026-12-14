"""Model comparison with temporal CV on the development frames, choice of the final model and its test score.

Protocol: the last 20 % of every recording (160 frames) are held-out test frames, used once at the end.
Every model is tuned by a grid search with 5-fold temporal block CV on the remaining development frames
(600 frames, with a 5-frame gap before the test part). The final model is chosen with the
one-standard-error rule, as in bending/.
"""

import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score

import helpers
from helpers import inner_cv, load_data, save_best_params, save_figure, save_table
from models import compared_models, simplicity_order


def tune(model, grid, x, y, cv):
    """Grid search with the given folds. Returns the refitted best model and its accuracy on every fold."""
    search = GridSearchCV(model, grid or {}, cv=cv, scoring="accuracy", n_jobs=-1).fit(x, y)
    folds = [search.cv_results_[f"split{k}_test_score"][search.best_index_] for k in range(len(cv))]
    params = {k: (list(v) if isinstance(v, tuple) else v) for k, v in search.best_params_.items()}
    return search.best_estimator_, np.array(folds), params


def one_standard_error_choice(results):
    """Simplest model whose mean CV accuracy is within one standard error of the best model."""
    best = results.cv_accuracy.idxmax()
    threshold = results.cv_accuracy[best] - results.cv_se[best]
    close = [m for m in simplicity_order if m in results.index and results.cv_accuracy[m] >= threshold - 1e-12]
    return close[0], threshold


def temporal_extrapolation(model, data, train_end=40, test_start=60):
    """Train on frames [0, train_end) of every recording and test on frames [test_start, 100): robustness to drift."""
    frame = data["ds"].frame_idx
    train, test = frame < train_end, frame >= test_start
    pred = clone(model).fit(data["x"][train], data["y"][train]).predict(data["x"][test])
    return accuracy_score(data["y"][test], pred)


def compare(data):
    """Tune every model on the development frames, score it on the test frames."""
    x, y, dev, test = data["x"], data["y"], data["dev"], data["test"]
    cv = inner_cv(data)
    random_cv = StratifiedKFold(helpers.n_folds, shuffle=True, random_state=helpers.seed)
    rows, fitted, params = [], {}, {}
    for name, (model, grid) in compared_models(helpers.seed).items():
        start = time.time()
        best, folds, params[name] = tune(model, grid, x[dev], y[dev], cv)
        pred = best.predict(x[test])
        rows.append({
            "model": name,
            "cv_accuracy": folds.mean(),
            "cv_std": folds.std(),
            "cv_se": folds.std() / np.sqrt(len(folds)),
            "random_cv_accuracy": cross_val_score(clone(best), x[dev], y[dev], cv=random_cv).mean(),
            "test_accuracy": accuracy_score(y[test], pred),
            "test_macro_f1": f1_score(y[test], pred, average="macro"),
            "extrapolation_accuracy": temporal_extrapolation(best, data),
            "time_s": time.time() - start,
        })
        fitted[name] = best
        print(f"{name} done ({rows[-1]['time_s']:.1f} s)")
    results = pd.DataFrame(rows).set_index("model")
    save_table(results, "model_comparison")
    save_table(results[["random_cv_accuracy", "cv_accuracy"]].rename(
        columns={"random_cv_accuracy": "accuracy_random_5fold", "cv_accuracy": "accuracy_temporal_5fold"}),
        "random_split_vs_temporal")
    save_best_params(params)
    return results, fitted


def plot_comparison(results, chosen):
    """Error rate per model: temporal CV on the development frames and held-out test frames."""
    order = list(results.index)[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True, constrained_layout=True)
    panels = [("cv_accuracy", "cv_std", "Temporal CV (development frames)"),
              ("test_accuracy", None, "Held-out test frames")]
    for ax, (col, err, title) in zip(axes, panels):
        r = results.loc[order]
        e = 100 * (1 - r[col])
        s = np.zeros(len(r)) if err is None else 100 * r[err].values
        ax.barh(order, e, xerr=None if err is None else s, color="tab:blue",
                error_kw={"ecolor": "k", "capsize": 3})
        for i, (v, sd) in enumerate(zip(e, s)):
            ax.text(v + sd + 1.5, i, f"{v:.1f}", va="center", fontsize=8)
        ax.set_xlim(0, 100)
        ax.set_xlabel("error rate per frame (%)")
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.3)
    axes[0].get_yticklabels()[order.index(chosen)].set_fontweight("bold")
    save_figure(fig, "model_comparison")


def plot_confusion(model, data, name):
    """Confusion matrix of the final model on the held-out test frames."""
    x, y, test, classes = data["x"], data["y"], data["test"], data["classes"]
    cm = confusion_matrix(y[test], model.predict(x[test]), labels=range(len(classes)))
    fig, ax = plt.subplots(figsize=(5.2, 4.6), constrained_layout=True)
    im = ax.imshow(cm, cmap="Blues", vmin=0)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                        color="w" if cm[i, j] > 0.6 * cm.max() else "k")
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("predicted gesture")
    ax.set_ylabel("true gesture")
    ax.set_title(f"{name}, held-out test frames")
    fig.colorbar(im, ax=ax, shrink=0.8, label="number of frames")
    save_figure(fig, "confusion_matrix")
    save_table(pd.DataFrame(cm, index=classes, columns=classes), "confusion_matrix")


if __name__ == "__main__":
    data = load_data()
    print(f"{len(data['y'])} frames, {data['x'].shape[1]} channels, {len(data['classes'])} gestures | "
          f"development {len(data['dev'])} frames, test {len(data['test'])} frames")
    results, fitted = compare(data)
    chosen, threshold = one_standard_error_choice(results)
    save_table(pd.DataFrame([{"best_cv_model": results.cv_accuracy.idxmax(), "threshold": threshold,
                              "chosen_model": chosen, "chosen_params": str(helpers.load_best_params()[chosen])}]),
               "model_choice", index=False)
    plot_comparison(results, chosen)
    plot_confusion(fitted[chosen], data, chosen)
