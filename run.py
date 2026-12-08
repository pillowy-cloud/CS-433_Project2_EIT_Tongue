"""
Reproduce the results of the project.

    python run.py                      # every task
    python run.py --task classification
    python run.py --task bending
    python run.py --task inflation

For now this runs simple *baselines* (logistic regression / ridge regression)
with the shared loader, preprocessing and leakage-free splits. Each part owner
replaces the baseline model of their task with the final model, keeping the
same evaluation so numbers stay comparable. Results go to results/<task>.json.
"""

import argparse
import json
import os

import numpy as np
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error

from src.data_loader import DEFAULT_DATA_DIR, load_bending, load_classification, load_inflation
from src.preprocessing import build_features, make_pipeline_with_scaler
from src.splits import leave_one_group_out, temporal_block_cv, temporal_holdout

SEED = 0
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def evaluate(model_factory, X, y, splits, kind):
    """Fit a fresh model on each split, return mean/std of the metrics over folds."""
    scores = []
    for tr, te in splits:
        model = model_factory().fit(X[tr], y[tr])
        pred = model.predict(X[te])
        if kind == "classification":
            scores.append({"accuracy": accuracy_score(y[te], pred),
                           "macro_f1": f1_score(y[te], pred, average="macro")})
        else:
            scores.append({"rmse": float(np.sqrt(mean_squared_error(y[te], pred))),
                           "mae": mean_absolute_error(y[te], pred)})
    keys = scores[0].keys()
    return {k: {"mean": float(np.mean([s[k] for s in scores])),
                "std": float(np.std([s[k] for s in scores])),
                "n_folds": len(scores)} for k in keys}


# --------------------------------------------------------------------------- #
# Part 1 – gesture classification (owner: Anna)
# --------------------------------------------------------------------------- #
def run_classification(data_dir):
    ds = load_classification(data_dir)
    X, y = build_features(ds), ds.y
    model = lambda: make_pipeline_with_scaler(LogisticRegression(max_iter=5000))  # TODO: final model
    return {
        "model": "StandardScaler + LogisticRegression (baseline)",
        "temporal_block_cv_5": evaluate(model, X, y, temporal_block_cv(ds, 5), "classification"),
        "temporal_holdout_last20pct": evaluate(model, X, y, [temporal_holdout(ds)], "classification"),
    }


# --------------------------------------------------------------------------- #
# Part 2a – bending distance regression (owner: TODO)
# --------------------------------------------------------------------------- #
def run_bending(data_dir):
    out = {"model": "baseline-diff + StandardScaler + RidgeCV (baseline)"}
    model = lambda: make_pipeline_with_scaler(RidgeCV(alphas=np.logspace(-2, 4, 25)))  # TODO: final model
    for direction in ["up", "down"]:
        ds = load_bending(direction, data_dir)
        X, y = build_features(ds, baseline="diff"), ds.y
        out[direction] = {
            "temporal_block_cv_5": evaluate(model, X, y, temporal_block_cv(ds, 5), "regression"),
            # interpolation test: each distance is predicted by a model that never saw it.
            # 0 cm appears twice (loading + '00' unloading), so leaving one of them out is easier.
            "leave_one_distance_out": evaluate(model, X, y, leave_one_group_out(ds), "regression"),
        }
    return out


# --------------------------------------------------------------------------- #
# Part 2b – inflation pressure regression (owner: TODO)
# --------------------------------------------------------------------------- #
def run_inflation(data_dir):
    ds = load_inflation(data_dir)
    X, y = build_features(ds, baseline="diff"), ds.y
    model = lambda: make_pipeline_with_scaler(RidgeCV(alphas=np.logspace(-2, 4, 25)))  # TODO: final model
    return {
        "model": "baseline-diff + StandardScaler + RidgeCV (baseline)",
        "leave_one_repetition_out": evaluate(model, X, y, leave_one_group_out(ds), "regression"),
    }


TASKS = {"classification": run_classification, "bending": run_bending, "inflation": run_inflation}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", choices=["all", *TASKS], default="all")
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    args = parser.parse_args()

    np.random.seed(SEED)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    for name in (TASKS if args.task == "all" else [args.task]):
        res = TASKS[name](args.data_dir)
        with open(os.path.join(RESULTS_DIR, f"{name}.json"), "w") as f:
            json.dump(res, f, indent=2)
        print(f"\n=== {name}\n{json.dumps(res, indent=2)}")


if __name__ == "__main__":
    main()
