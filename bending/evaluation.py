"""Cross-validation, metrics and the model selection rule."""

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, LeaveOneGroupOut


def regression_metrics(y, p):
    """MAE, RMSE, R2, MAE as % of the range of y and MAE on the interior levels (no extrapolation)."""
    mae = mean_absolute_error(y, p)
    interior = (y > y.min()) & (y < y.max())
    return {
        "mae": mae,
        "rmse": np.sqrt(mean_squared_error(y, p)),
        "r2": r2_score(y, p),
        "mae_pct_range": 100 * mae / (y.max() - y.min()),
        "mae_interior_levels": mean_absolute_error(y[interior], p[interior]),
    }


def predict_leave_one_group_out(model, grid, x, y, groups, n_jobs=-1):
    """Out-of-group predictions: every group is predicted by a model that never saw it.

    If a hyper-parameter grid is given, it is tuned with an inner leave-one-group-out on the
    training groups only (nested cross-validation).
    """
    predictions = np.empty(len(y))
    for train, test in LeaveOneGroupOut().split(x, y, groups):
        if grid:
            search = GridSearchCV(clone(model), grid, cv=LeaveOneGroupOut(),
                                  scoring="neg_mean_absolute_error", n_jobs=n_jobs)
            fitted = search.fit(x[train], y[train], groups=groups[train]).best_estimator_
        else:
            fitted = clone(model).fit(x[train], y[train])
        predictions[test] = np.ravel(fitted.predict(x[test]))
    return predictions


def fit_with_grid(model, grid, x, y, groups):
    """Tune on all groups with leave-one-group-out and refit on everything (used for the final models)."""
    if not grid:
        return clone(model).fit(x, y), {}
    search = GridSearchCV(clone(model), grid, cv=LeaveOneGroupOut(),
                          scoring="neg_mean_absolute_error", n_jobs=-1).fit(x, y, groups=groups)
    return search.best_estimator_, search.best_params_


def block_average(p, y, files, k):
    """Average the predictions over blocks of k consecutive frames inside each file."""
    pb, yb = [], []
    for f in pd.unique(files):
        idx = np.where(files == f)[0]
        for b in range(len(idx) // k):
            sel = idx[b * k:(b + 1) * k]
            pb.append(p[sel].mean())
            yb.append(y[sel[0]])
    return np.array(pb), np.array(yb)


def block_means(v, k):
    """Means of consecutive blocks of k values."""
    n = len(v) // k
    return v[:n * k].reshape(n, k).mean(axis=1)


def fold_errors(y, p):
    """MAE of every held-out level."""
    return np.array([mean_absolute_error(y[y == level], p[y == level]) for level in np.unique(y)])


def one_standard_error_choice(predictions, simplicity_order):
    """Pick one model for both directions with the one-standard-error rule.

    In each direction a model is admissible if its MAE is within one standard error of the best
    model's MAE (standard error = std of the best model's fold errors / sqrt(number of folds)).
    The common model is the simplest one that is admissible in every direction
    (Hastie, Tibshirani and Friedman, The Elements of Statistical Learning, sec. 7.10).
    """
    rows, admissible = [], {}
    for direction, preds in predictions.items():
        y = preds["y"]
        mae = {name: mean_absolute_error(y, preds[name]) for name in simplicity_order}
        best = min(mae, key=mae.get)
        errors = fold_errors(y, preds[best])
        se = np.std(errors, ddof=1) / np.sqrt(len(errors))
        admissible[direction] = [n for n in simplicity_order if mae[n] <= mae[best] + se]
        for name in simplicity_order:
            rows.append({"direction": direction, "model": name, "mae": mae[name], "best": best,
                         "standard_error": se, "threshold": mae[best] + se,
                         "within_one_se": name in admissible[direction]})
    common = next(n for n in simplicity_order if all(n in a for a in admissible.values()))
    return common, pd.DataFrame(rows)


def poly_r2(x, v, degree):
    """R2 of a least-squares polynomial fit (degree 1 = line, 2 = parabola)."""
    coef = np.polyfit(x, v, degree)
    return 1 - ((v - np.polyval(coef, x)) ** 2).sum() / ((v - v.mean()) ** 2).sum()


def line_fit(x, v):
    """Fit v = a x + b and return slope, intercept, R2 and the largest deviation from the line."""
    a, b = np.polyfit(x, v, 1)
    fitted = a * x + b
    r2 = 1 - ((v - fitted) ** 2).sum() / ((v - v.mean()) ** 2).sum()
    return a, b, r2, np.abs(v - fitted).max()
