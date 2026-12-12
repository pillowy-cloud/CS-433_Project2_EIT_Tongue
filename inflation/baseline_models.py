import argparse
import os

import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import DATA, load_inflation, loro, per_rep_rmse, plot_true_vs_pred, scores

MODELS = {
    "Mean (reference)": lambda: DummyRegressor(),
    "Ridge": lambda: make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 4, 30))),
    "PLS (5 comp.)": lambda: make_pipeline(StandardScaler(), PLSRegression(n_components=5)),
    "Random forest": lambda: RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=0),
}


def main():
    parser = argparse.ArgumentParser(description="First look: 4 simple models, leave-one-repetition-out.")
    parser.add_argument("--data", default=DATA)
    parser.add_argument("--out", default="results")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    x, y, rep, _ = load_inflation(args.data)
    x = x[:, x.std(axis=0) > 0]
    print(f"Loaded {x.shape[0]} frames, {x.shape[1]} useful values each, "
          f"repetitions {sorted(set(rep.tolist()))}, pressures {sorted(set(y.tolist()))} kPa\n")

    rows = []
    best_name, best_pred, best_rmse = None, None, np.inf
    for name, make_model in MODELS.items():
        pred = loro(make_model, x, y, rep)
        per_rep = per_rep_rmse(y, pred, rep)
        rmse, mae, r2 = scores(y, pred)
        rows.append((name, rmse, mae, r2, per_rep))
        print(f"{name:18s} RMSE {rmse:5.2f} kPa | MAE {mae:5.2f} kPa | R2 {r2:5.3f} "
              f"| RMSE per held-out repetition {np.round(per_rep, 2)}")
        if rmse < best_rmse:
            best_name, best_pred, best_rmse = name, pred, rmse

    with open(os.path.join(args.out, "inflation_results.csv"), "w") as f:
        f.write("model,rmse_kPa,mae_kPa,r2,"
                + ",".join(f"rmse_rep{r}" for r in np.unique(rep)) + "\n")
        for name, rmse, mae, r2, per_rep in rows:
            f.write(f"{name},{rmse:.3f},{mae:.3f},{r2:.4f},"
                    + ",".join(f"{v:.3f}" for v in per_rep) + "\n")

    plot_true_vs_pred(y, best_pred, rep, f"Inflation, {best_name}, RMSE {best_rmse:.2f} kPa",
                      os.path.join(args.out, "inflation_true_vs_pred.png"))
    print(f"\nBest model: {best_name}. Saved {args.out}/inflation_results.csv "
          f"and {args.out}/inflation_true_vs_pred.png")


if __name__ == "__main__":
    main()
