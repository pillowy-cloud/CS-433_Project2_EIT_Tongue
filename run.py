"""Reproduce the results of the project: python run.py [--task classification|bending|inflation]."""

import argparse
import json
import os

import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error

from src.data_loader import DEFAULT_DATA_DIR, load_bending, load_classification, load_inflation
from src.preprocessing import build_features, make_pipeline_with_scaler
from src.splits import leave_one_group_out, temporal_block_cv, temporal_holdout

SEED = 0
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def metrics(y_true, pred, kind):
    """Scores of one fold."""
    if kind == "classification":
        return {"accuracy": accuracy_score(y_true, pred),
                "macro_f1": f1_score(y_true, pred, average="macro")}
    return {"rmse": float(np.sqrt(mean_squared_error(y_true, pred))),
            "mae": mean_absolute_error(y_true, pred)}


def evaluate(model_factory, X, y, splits, kind, clip=None):
    """Fit a fresh model on each split, return mean/std of the metrics over folds.

    clip : optional (low, high) range the predictions are clipped to (regression only).
    """
    scores = []
    for tr, te in splits:
        model = model_factory().fit(X[tr], y[tr])
        pred = model.predict(X[te])
        if clip is not None:
            pred = np.clip(pred, *clip)
        scores.append(metrics(y[te], pred, kind))
    return {k: {"mean": float(np.mean([s[k] for s in scores])),
                "std": float(np.std([s[k] for s in scores])),
                "n_folds": len(scores)}
            for k in scores[0]}


def run_classification(data_dir):
    """Final gesture model: LDA with shrinkage (full analysis: classification/run_all.py).

    The last 20 % of every recording is held out; the temporal CV runs on the remaining frames only.
    """
    from classification.models import final_model

    ds = load_classification(data_dir)
    X, y = build_features(ds), ds.y
    dev, test = temporal_holdout(ds, test_frac=0.2, gap=5)
    dev_cv = [(dev[tr], dev[te]) for tr, te in temporal_block_cv(ds.subset(dev), n_blocks=5, gap=5)]
    return {
        "model": "StandardScaler + LDA (lsqr solver, Ledoit-Wolf shrinkage), raw voltages (final)",
        "temporal_block_cv_5_on_development_frames": evaluate(final_model, X, y, dev_cv, "classification"),
        "held_out_test_last20pct": evaluate(final_model, X, y, [(dev, test)], "classification"),
    }


def run_bending(data_dir):
    """Final bending model: Ridge on 2-6 cm, leave-one-level-out (full analysis: bending/run_all.py)."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "bending"))
    import helpers
    from evaluation import block_average, predict_leave_one_group_out, regression_metrics
    from models import ridge_model

    helpers.data_dir = Path(data_dir)
    data = helpers.load_static_data()
    out = {"model": "baseline-diff + StandardScaler + Ridge (final, same model for up and down), levels 2-6 cm",
           "evaluation": "leave-one-level-out, alpha chosen by an inner leave-one-level-out"}
    for direction in ["up", "down"]:
        x, y, meta = helpers.select_for_models(data, direction)
        p = predict_leave_one_group_out(*ridge_model(), x, y, meta.level_cm.values)
        pb, yb = block_average(p, y, meta.file.values, 10)
        scores = {k: float(v) for k, v in regression_metrics(y, p).items()}
        scores["mae_10_frame_average"] = float(abs(pb - yb).mean())
        out[direction] = scores
    return out


def run_inflation(data_dir):
    ds = load_inflation(data_dir)
    # Final model: raw 208 voltages, only standardised. Baseline subtraction made the
    # error worse (RMSE 1.40 vs 0.87 kPa, see inflation/compare_models.py).
    X, y = build_features(ds), ds.y

    def model():
        return make_pipeline_with_scaler(RidgeCV(alphas=np.logspace(-3, 4, 30)))

    return {
        "model": "StandardScaler + RidgeCV on raw voltages, predictions clipped to 0-25 kPa (final; details in inflation/)",
        "leave_one_repetition_out": evaluate(model, X, y, leave_one_group_out(ds), "regression", clip=(0, 25)),
    }


TASKS = {"classification": run_classification, "bending": run_bending, "inflation": run_inflation}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", choices=["all", *TASKS], default="all")
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    args = parser.parse_args()

    np.random.seed(SEED)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    names = list(TASKS) if args.task == "all" else [args.task]
    for name in names:
        res = TASKS[name](args.data_dir)
        with open(os.path.join(RESULTS_DIR, f"{name}.json"), "w") as f:
            json.dump(res, f, indent=2)
        print(f"\n=== {name}\n{json.dumps(res, indent=2)}")


if __name__ == "__main__":
    main()

