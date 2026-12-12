import argparse
import itertools
import os
import time
import warnings

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from common import DATA, load_inflation, scores

warnings.filterwarnings("ignore")


def train_mlp(x_tr, y_tr, x_te, y_te, lr, batch, hidden, epochs, alpha=1.0, seed=0):
    """Train an MLP epoch by epoch and return the train and test RMSE curves."""
    scaler = StandardScaler().fit(x_tr)
    x_tr, x_te = scaler.transform(x_tr), scaler.transform(x_te)
    net = MLPRegressor(hidden_layer_sizes=hidden, learning_rate_init=lr, batch_size=batch,
                       alpha=alpha, solver="adam", random_state=seed)
    rng = np.random.default_rng(seed)
    train_curve, test_curve = [], []
    for _ in range(epochs):
        order = rng.permutation(len(y_tr))
        net.partial_fit(x_tr[order], y_tr[order])
        train_curve.append(scores(y_tr, net.predict(x_tr))[0])
        test_curve.append(scores(y_te, np.clip(net.predict(x_te), 0, 25))[0])
    return np.array(train_curve), np.array(test_curve)


def exp_hyperparams(x, y, rep, out, epochs):
    print("\n[7] Neural network: hyperparameter search (leave-one-repetition-out)")
    grid = {
        "lr": [1e-2, 1e-3, 1e-4],
        "batch": [32, 128],
        "hidden": [(64,), (128, 64)],
    }
    rows, curves = [], {}
    for lr, batch, hidden in itertools.product(grid["lr"], grid["batch"], grid["hidden"]):
        t = time.time()
        tr_all, te_all = [], []
        for r in np.unique(rep):
            tr, te = rep != r, rep == r
            a, b = train_mlp(x[tr], y[tr], x[te], y[te], lr, batch, hidden, epochs)
            tr_all.append(a)
            te_all.append(b)
        tr_mean, te_mean = np.mean(tr_all, 0), np.mean(te_all, 0)
        best_epoch = int(np.argmin(te_mean)) + 1
        rows.append((lr, batch, hidden, te_mean[-1], best_epoch, te_mean.min(), tr_mean[-1]))
        curves[(lr, batch, hidden)] = (tr_mean, te_mean)
        print(f"  lr {lr:g}  batch {batch:3d}  hidden {str(hidden):9s} -> "
              f"RMSE after {epochs} epochs {te_mean[-1]:.2f} (best {te_mean.min():.2f} at epoch {best_epoch}) "
              f"| train {tr_mean[-1]:.2f} | {time.time() - t:.0f}s")

    with open(os.path.join(out, "table_nn_hyperparams.csv"), "w") as f:
        f.write("learning_rate,batch_size,hidden_layers,rmse_final_kPa,best_epoch,"
                "rmse_best_epoch_kPa,rmse_train_kPa\n")
        for lr, batch, hidden, final, be, best, train in rows:
            f.write(f"{lr:g},{batch},{'-'.join(map(str, hidden))},{final:.3f},{be},{best:.3f},{train:.3f}\n")

    best = min(rows, key=lambda row: row[3])
    lr_b, batch_b, hidden_b = best[0], best[1], best[2]
    plt.figure(figsize=(6, 4.2))
    for lr, colour in zip(grid["lr"], ["#d62728", "#1f77b4", "#2ca02c"]):
        tr_c, te_c = curves[(lr, batch_b, hidden_b)]
        ep = np.arange(1, epochs + 1)
        plt.plot(ep, te_c, color=colour, label=f"lr {lr:g}, held-out repetition")
        plt.plot(ep, tr_c, color=colour, ls="--", alpha=0.7, label=f"lr {lr:g}, training")
    plt.yscale("log")
    plt.xlabel("epoch")
    plt.ylabel("RMSE (kPa, log scale)")
    plt.title(f"Neural network training (batch {batch_b}, hidden {hidden_b})")
    plt.legend(fontsize=7, ncol=2)
    plt.tight_layout()
    plt.savefig(os.path.join(out, "fig7_nn_training_curves.png"), dpi=150)
    plt.close()
    print(f"  best: lr {lr_b:g}, batch {batch_b}, hidden {hidden_b}, RMSE {best[3]:.2f} kPa")
    return lr_b, batch_b, hidden_b


def add_noise(x, y, rep, copies, strength, seed=0):
    """Add noisy copies of the frames, scaled by the sensor's own frame-to-frame noise."""
    rng = np.random.default_rng(seed)
    natural = np.mean([x[(rep == r) & (y == p)].std(0) for r in np.unique(rep) for p in np.unique(y)],
                      axis=0)
    xs, ys = [x], [y]
    for _ in range(copies):
        xs.append(x + rng.normal(0, 1, x.shape) * natural * strength)
        ys.append(y)
    return np.vstack(xs), np.concatenate(ys)


def exp_augmentation(x, y, rep, out, lr, batch, hidden, epochs):
    print("\n[8] Data augmentation: add noisy copies of the training frames")
    rows = []
    for strength in [0, 0.5, 1, 2]:
        res = {}
        ridge_pred, nn_sq = np.zeros_like(y), []
        for r in np.unique(rep):
            tr, te = rep != r, rep == r
            if strength == 0:
                x_aug, y_aug = x[tr], y[tr]
            else:
                x_aug, y_aug = add_noise(x[tr], y[tr], rep[tr], 2, strength)
            sc = StandardScaler().fit(x_aug)
            m = Ridge(alpha=30).fit(sc.transform(x_aug), y_aug)
            ridge_pred[te] = np.clip(m.predict(sc.transform(x[te])), 0, 25)
            _, te_curve = train_mlp(x_aug, y_aug, x[te], y[te], lr, batch, hidden, epochs)
            nn_sq.append(te_curve[-1] ** 2)
        res["Ridge"] = scores(y, ridge_pred)[0]
        res["Neural network"] = np.sqrt(np.mean(nn_sq))
        rows.append((strength, res["Ridge"], res["Neural network"]))
        label = "no augmentation" if strength == 0 else f"noise x{strength:g}"
        print(f"  {label:16s} Ridge {res['Ridge']:.2f} | Neural network {res['Neural network']:.2f}")
    with open(os.path.join(out, "table_augmentation.csv"), "w") as f:
        f.write("noise_strength,rmse_ridge_kPa,rmse_nn_kPa\n")
        for s, a, b in rows:
            f.write(f"{s:g},{a:.3f},{b:.3f}\n")


def main():
    parser = argparse.ArgumentParser(description="Neural network: hyperparameters, training curves, augmentation.")
    parser.add_argument("--data", default=DATA)
    parser.add_argument("--out", default="results")
    parser.add_argument("--epochs", type=int, default=100)
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()

    x_all, y, rep, _ = load_inflation(args.data)
    x = x_all[:, x_all.std(0) > 0]
    print(f"Loaded {len(y)} frames x {x.shape[1]} useful values")

    lr, batch, hidden = exp_hyperparams(x, y, rep, args.out, args.epochs)
    exp_augmentation(x, y, rep, args.out, lr, batch, hidden, args.epochs)
    print(f"\nDone in {time.time() - t0:.0f}s. Tables and figures are in {args.out}/")


if __name__ == "__main__":
    main()
