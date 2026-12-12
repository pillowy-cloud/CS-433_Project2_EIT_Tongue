import argparse
import os
import time
import warnings

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from common import DATA, RIDGE_ALPHAS, load_inflation, loro, per_rep_rmse, plot_true_vs_pred, scaled, \
    scores, tuned

warnings.filterwarnings("ignore")


def tuned_ridge(pipeline=None):
    """Ridge with its penalty tuned on the training repetitions."""
    if pipeline is None:
        pipeline = scaled(Ridge())
    return tuned(pipeline, {"model__alpha": RIDGE_ALPHAS})


MODELS = {
    "Mean (reference)": (lambda: DummyRegressor(), None),
    "Least squares": (lambda: scaled(LinearRegression()), None),
    "Ridge": (lambda: scaled(Ridge()), {"model__alpha": RIDGE_ALPHAS}),
    "Lasso": (lambda: scaled(Lasso(max_iter=20000)),
              {"model__alpha": np.logspace(-4, -1, 7)}),
    "Kernel ridge (RBF)": (lambda: scaled(KernelRidge(kernel="rbf")),
                           {"model__alpha": [0.01, 0.1, 1], "model__gamma": [1e-4, 1e-3, 1e-2]}),
    "k-nearest neighbours": (lambda: scaled(KNeighborsRegressor()),
                             {"model__n_neighbors": [5, 10, 20, 50]}),
    "Random forest": (lambda: RandomForestRegressor(n_estimators=300, random_state=0, n_jobs=-1),
                      {"max_features": ["sqrt", 0.3]}),
    "Gradient boosting": (lambda: HistGradientBoostingRegressor(random_state=0),
                          {"learning_rate": [0.05, 0.1]}),
    "Neural network (MLP)": (lambda: scaled(MLPRegressor(max_iter=2000, random_state=0)),
                             {"model__hidden_layer_sizes": [(64,), (128, 64)],
                              "model__alpha": [0.1, 1, 10]}),
}


def exp_models(x, y, rep, out):
    print("\n[1] Model comparison (nested leave-one-repetition-out)")
    rows, preds = [], {}
    for name, (make, grid) in MODELS.items():
        t = time.time()
        pred = loro(lambda: tuned(make(), grid), x, y, rep)
        rmse, mae, r2 = scores(y, pred)
        reps = per_rep_rmse(y, pred, rep)
        rows.append((name, rmse, mae, r2, reps))
        preds[name] = pred
        print(f"  {name:22s} RMSE {rmse:5.2f} | MAE {mae:5.2f} | R2 {r2:6.3f} | "
              f"per rep {np.round(reps, 2)} | {time.time() - t:4.0f}s")
    with open(os.path.join(out, "table_models.csv"), "w") as f:
        f.write("model,rmse_kPa,mae_kPa,r2,rmse_rep1,rmse_rep2,rmse_rep3\n")
        for name, rmse, mae, r2, reps in rows:
            f.write(f"{name},{rmse:.3f},{mae:.3f},{r2:.4f}," + ",".join(f"{v:.3f}" for v in reps) + "\n")

    order = sorted(rows, key=lambda row: row[1])
    plt.figure(figsize=(7, 4))
    names = [row[0] for row in order]
    plt.barh(names, [row[1] for row in order], color="#7aa6d8")
    for i, row in enumerate(order):
        plt.scatter(row[4], [i] * 3, color="k", s=12, zorder=3,
                    label="one held-out repetition" if i == 0 else None)
        plt.text(row[1] + 0.1, i, f"{row[1]:.2f}", va="center", fontsize=8)
    plt.gca().invert_yaxis()
    plt.xlabel("RMSE on the held-out repetition (kPa), lower is better")
    plt.title("Inflation pressure: model comparison")
    plt.xlim(0, max(row[1] for row in order) * 1.15)
    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(os.path.join(out, "fig1_models.png"), dpi=150)
    plt.close()
    best = order[0][0] if order[0][0] != "Mean (reference)" else order[1][0]
    return best, preds[best]


def exp_preprocessing(x, y, rep, base, out):
    print("\n[2] Which input works best? (Ridge, nested)")
    useful = x.std(0) > 0
    options = {
        "raw values": x[:, useful],
        "minus baseline": (x - base)[:, useful],
        "divided by frame mean": (x / x[:, useful].mean(1, keepdims=True))[:, useful],
    }
    rows = []
    for name, feats in options.items():
        pred = loro(tuned_ridge, feats, y, rep)
        rows.append((name, *scores(y, pred)))
        print(f"  {name:22s} RMSE {rows[-1][1]:5.2f}")
    for k in [5, 10, 20, 50]:
        pipeline = Pipeline([("scale", StandardScaler()), ("pca", PCA(k, random_state=0)), ("model", Ridge())])
        pred = loro(lambda: tuned_ridge(pipeline), x[:, useful], y, rep)
        rows.append((f"PCA {k} components", *scores(y, pred)))
        print(f"  {rows[-1][0]:22s} RMSE {rows[-1][1]:5.2f}")
    with open(os.path.join(out, "table_preprocessing.csv"), "w") as f:
        f.write("input,rmse_kPa,mae_kPa,r2\n")
        for row in rows:
            f.write(f"{row[0]},{row[1]:.3f},{row[2]:.3f},{row[3]:.4f}\n")


def exp_regularization(x, y, rep, out):
    print("\n[3] Ridge: effect of the penalty alpha")
    alphas = np.logspace(-3, 5, 17)
    train_err, test_err = [], []
    for a in alphas:
        tr_e, te_e = [], []
        for r in np.unique(rep):
            tr, te = rep != r, rep == r
            m = scaled(Ridge(alpha=a)).fit(x[tr], y[tr])
            tr_e.append(scores(y[tr], m.predict(x[tr]))[0])
            te_e.append(scores(y[te], np.clip(m.predict(x[te]), 0, 25))[0])
        train_err.append(np.mean(tr_e))
        test_err.append(np.mean(te_e))
    best = alphas[int(np.argmin(test_err))]
    print(f"  best alpha {best:g}, test RMSE {min(test_err):.2f}")
    plt.figure(figsize=(5.5, 4))
    plt.semilogx(alphas, train_err, "o-", label="training repetitions")
    plt.semilogx(alphas, test_err, "o-", label="held-out repetition")
    plt.axvline(best, color="grey", ls="--", label=f"best alpha = {best:.3g}")
    plt.xlabel("Ridge penalty alpha (log scale)")
    plt.ylabel("RMSE (kPa)")
    plt.title("Effect of the Ridge penalty")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out, "fig2_regularization.png"), dpi=150)
    plt.close()


def exp_frame_averaging(x, y, rep, out):
    print("\n[4] Averaging the prediction over k consecutive frames (Ridge)")
    pred = loro(tuned_ridge, x, y, rep)
    ks = [1, 2, 5, 10, 20, 50]
    res = []
    for k in ks:
        pa, ya, ra = [], [], []
        for r in np.unique(rep):
            for p in np.unique(y):
                chunk = pred[(rep == r) & (y == p)]
                for i in range(0, len(chunk) - k + 1, k):
                    pa.append(chunk[i:i + k].mean())
                    ya.append(p)
                    ra.append(r)
        pa, ya, ra = np.array(pa), np.array(ya), np.array(ra)
        res.append(per_rep_rmse(ya, pa, ra))
        print(f"  k = {k:2d}: RMSE {scores(ya, pa)[0]:.2f}")
    res = np.array(res)
    plt.figure(figsize=(5.5, 4))
    plt.errorbar(ks, res.mean(1), yerr=res.std(1), fmt="o-", capsize=4)
    plt.xscale("log")
    plt.xticks(ks, [str(k) for k in ks])
    plt.xlabel("number of consecutive frames averaged")
    plt.ylabel("RMSE on held-out repetition (kPa)")
    plt.title("Averaging frames removes random noise")
    plt.tight_layout()
    plt.savefig(os.path.join(out, "fig3_frame_averaging.png"), dpi=150)
    plt.close()


def exp_unseen_pressure(x, y, rep, out):
    print("\n[5] Unseen pressure: train WITHOUT one pressure level, test on it")
    preds = {}
    for p in [5, 10, 15, 20]:
        values = []
        for r in np.unique(rep):
            tr = (rep != r) & (y != p)
            te = (rep == r) & (y == p)
            m = tuned_ridge()
            m.fit(x[tr], y[tr], groups=rep[tr])
            values.append(np.clip(m.predict(x[te]), 0, 25))
        preds[p] = np.concatenate(values)
        print(f"  never saw {p:2d} kPa -> predicts {preds[p].mean():5.2f} +- {preds[p].std():.2f} kPa")
    plt.figure(figsize=(5.5, 4))
    plt.boxplot([preds[p] for p in preds], positions=list(preds), widths=2.5)
    plt.plot([0, 25], [0, 25], "k--", label="perfect")
    plt.xlim(0, 25)
    plt.ylim(0, 25)
    plt.xticks(list(preds))
    plt.xlabel("pressure removed from training (kPa)")
    plt.ylabel("predicted pressure (kPa)")
    plt.title("Interpolation to a pressure never seen in training")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out, "fig4_unseen_pressure.png"), dpi=150)
    plt.close()


def exp_sensor_map(x, y, rep, useful, out):
    print("\n[6] Which sensors does Ridge use?")
    m = tuned_ridge()
    m.fit(x, y, groups=rep)
    coef = m.best_estimator_.named_steps["model"].coef_
    grid = np.full(256, np.nan)
    grid[useful] = np.abs(coef)
    grid = grid.reshape(16, 16)  # row = current injection, column = measurement pair
    plt.figure(figsize=(5.5, 4.5))
    plt.imshow(grid, cmap="viridis")
    plt.colorbar(label="|weight| (standardized input)")
    plt.xlabel("measurement pair (1-16)")
    plt.ylabel("current injection (1-16)")
    plt.xticks(range(0, 16, 3), range(1, 17, 3))
    plt.yticks(range(0, 16, 3), range(1, 17, 3))
    plt.title("Importance of each measurement (white = always 0)")
    plt.tight_layout()
    plt.savefig(os.path.join(out, "fig5_sensor_map.png"), dpi=150)
    plt.close()
    top = np.argsort(-np.nan_to_num(grid.ravel()))[:5]
    print("  top 5 measurements (injection, pair):", [(int(i // 16 + 1), int(i % 16 + 1)) for i in top])


def main():
    parser = argparse.ArgumentParser(description="Compare 9 tuned models and the input choices (fig1-fig6).")
    parser.add_argument("--data", default=DATA)
    parser.add_argument("--out", default="results")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()

    x_all, y, rep, base = load_inflation(args.data)
    useful = x_all.std(0) > 0
    x = x_all[:, useful]
    print(f"Loaded {len(y)} frames x {x.shape[1]} useful values, "
          f"repetitions {sorted(set(rep.tolist()))}, pressures {sorted(set(y.tolist()))} kPa")

    best, best_pred = exp_models(x, y, rep, args.out)
    exp_preprocessing(x_all, y, rep, base, args.out)
    exp_regularization(x, y, rep, args.out)
    exp_frame_averaging(x, y, rep, args.out)
    exp_unseen_pressure(x, y, rep, args.out)
    exp_sensor_map(x, y, rep, useful, args.out)
    plot_true_vs_pred(y, best_pred, rep, f"{best}, RMSE {scores(y, best_pred)[0]:.2f} kPa",
                      os.path.join(args.out, "fig6_true_vs_pred.png"))
    print(f"\nDone in {time.time() - t0:.0f}s. Best model: {best}. Figures and tables are in {args.out}/")


if __name__ == "__main__":
    main()
