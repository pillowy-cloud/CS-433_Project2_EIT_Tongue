import argparse
import os
import time
import warnings

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.feature_selection import RFE
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.preprocessing import StandardScaler

from common import DATA, RIDGE_ALPHAS, channel_names, load_inflation, scaled, scores

warnings.filterwarnings("ignore")
KS = [1, 2, 3, 5, 8, 10, 15, 20, 30, 50, 75, 100, 150, 208]
N_RANDOM = 20


def best_alpha(x, y, rep):
    """Ridge penalty picked by leave-one-repetition-out on (x, y) only."""
    search = GridSearchCV(scaled(Ridge()), {"model__alpha": RIDGE_ALPHAS},
                          cv=GroupKFold(n_splits=len(np.unique(rep))),
                          scoring="neg_root_mean_squared_error", n_jobs=-1)
    search.fit(x, y, groups=rep)
    return search.best_params_["model__alpha"]


def rank_channels(x, y, rep):
    """Rank the columns of x by RFE and by Ridge weight, best first."""
    alpha = best_alpha(x, y, rep)
    z = StandardScaler().fit_transform(x)
    weight = np.abs(Ridge(alpha=alpha).fit(z, y).coef_)
    by_weight = np.argsort(-weight)
    rfe = RFE(Ridge(alpha=alpha), n_features_to_select=1, step=1).fit(z, y)
    by_rfe = np.argsort(rfe.ranking_, kind="stable")
    return {"RFE": by_rfe, "Ridge weight": by_weight}


def test_rmse(cols, x_tr, y_tr, r_tr, x_te, y_te):
    """Train Ridge on the chosen columns and return the test RMSE."""
    alpha = best_alpha(x_tr[:, cols], y_tr, r_tr)
    model = scaled(Ridge(alpha=alpha)).fit(x_tr[:, cols], y_tr)
    return scores(y_te, np.clip(model.predict(x_te[:, cols]), 0, 25))[0]


def error_curve(x, y, rep):
    """Held-out RMSE vs number of channels kept, ranking made inside each split."""
    reps = np.unique(rep)
    res = {m: np.zeros((len(KS), len(reps))) for m in ["RFE", "Ridge weight", "Random"]}
    fold_rankings = []
    rng = np.random.default_rng(0)
    for f, r in enumerate(reps):
        tr, te = rep != r, rep == r
        rankings = rank_channels(x[tr], y[tr], rep[tr])
        fold_rankings.append(rankings["RFE"])
        for i, k in enumerate(KS):
            for m in ["RFE", "Ridge weight"]:
                res[m][i, f] = test_rmse(rankings[m][:k], x[tr], y[tr], rep[tr], x[te], y[te])
            res["Random"][i, f] = np.mean([
                test_rmse(rng.choice(x.shape[1], k, replace=False), x[tr], y[tr], rep[tr], x[te], y[te])
                for _ in range(N_RANDOM if k < x.shape[1] else 1)])
        print(f"  held-out repetition {r}: done")
    return res, fold_rankings


def stability(fold_rankings, k):
    """Jaccard overlap of the top-k channels between folds, and how many are in all."""
    sets = [set(fr[:k].tolist()) for fr in fold_rankings]
    pairs = [(a, b) for i, a in enumerate(sets) for b in sets[i + 1:]]
    jaccard = np.mean([len(a & b) / len(a | b) for a, b in pairs])
    in_all = len(set.intersection(*sets))
    return jaccard, in_all


def times_chosen(fold_rankings, k, n):
    count = np.zeros(n, int)
    for fr in fold_rankings:
        count[fr[:k]] += 1
    return count


def fig_curve(res, out):
    plt.figure(figsize=(6.5, 4.2))
    styles = {"RFE": ("o-", "#1f77b4"), "Ridge weight": ("s--", "#ff7f0e"), "Random": ("^:", "grey")}
    for m, (fmt, col) in styles.items():
        plt.errorbar(KS, res[m].mean(1), yerr=res[m].std(1), fmt=fmt, color=col,
                     capsize=3, ms=4, label=f"picked by {m}" if m != "Random" else "random channels")
    full = res["RFE"][-1].mean()
    plt.axhline(full, color="k", lw=0.8, ls="--", label=f"all 208 channels ({full:.2f} kPa)")
    plt.xscale("log")
    plt.xticks(KS, [str(k) for k in KS], fontsize=7)
    plt.ylim(0, min(6, plt.ylim()[1]))
    plt.xlabel("number of measurement channels kept (log scale)")
    plt.ylabel("RMSE on held-out repetition (kPa)")
    plt.title("How many measurements are needed?")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(out, "fig8_channels_curve.png"), dpi=150)
    plt.close()


def fig_map(final_rank, fold_rankings, useful, out):
    n = len(final_rank)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4))
    cmap = matplotlib.colors.ListedColormap(["#eeeeee", "#c6dbef", "#6baed6", "#08519c"])
    for ax, k in zip(axes, [10, 20, 50]):
        grid = np.full(256, np.nan)
        grid[useful] = 0
        chosen = times_chosen(fold_rankings, k, n)
        kept = np.zeros(n, bool)
        kept[final_rank[:k]] = True
        grid[np.flatnonzero(useful)] = chosen
        im = ax.imshow(grid.reshape(16, 16), cmap=cmap, vmin=-0.5, vmax=3.5)
        rows, cols = np.divmod(np.flatnonzero(useful)[kept], 16)
        ax.scatter(cols, rows, marker="x", color="red", s=22, lw=1.2)
        ax.set_title(f"top {k} channels")
        ax.set_xlabel("measurement pair j (electrodes j, j+1)")
        ax.set_xticks(range(0, 16, 3), range(1, 17, 3))
        ax.set_yticks(range(0, 16, 3), range(1, 17, 3))
    axes[0].set_ylabel("current injection i (electrodes i, i+1)")
    cbar = fig.colorbar(im, ax=axes, ticks=[0, 1, 2, 3], fraction=0.02)
    cbar.set_label("picked in how many of the 3 training splits")
    fig.suptitle("Kept channels (red x = picked using all data; white = always 0)", y=0.99)
    plt.savefig(os.path.join(out, "fig9_channels_map.png"), dpi=150, bbox_inches="tight")
    plt.close()


def fig_geometry(final_rank, useful, out):
    inj, meas, offset = channel_names(useful)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    ax = axes[0]
    width = 0.27
    for s, (k, col) in enumerate([(10, "#08519c"), (20, "#6baed6"), (50, "#c6dbef")]):
        top = final_rank[:k]
        use = np.zeros(16)
        for i, j in zip(inj[top], meas[top]):
            for e in {i, i % 16 + 1, j, j % 16 + 1}:
                use[e - 1] += 1
        ax.bar(np.arange(1, 17) + (s - 1) * width, use / k, width, color=col, label=f"top {k}")
    ax.axhline(4 / 16, color="k", ls="--", lw=0.8, label="if channels were spread evenly")
    ax.set_xticks(range(1, 17))
    ax.set_xlabel("electrode number (around the skin)")
    ax.set_ylabel("share of kept channels touching it")
    ax.set_title("Which electrodes do the kept channels use?")
    ax.legend(fontsize=8)

    ax = axes[1]
    bins = np.arange(1.5, 15.5)
    all_share = np.histogram(offset, bins)[0] / len(offset)
    ax.bar(range(2, 15), all_share, color="#dddddd", label="all 208 channels")
    for k, col, fmt in [(10, "#08519c", "o-"), (20, "#6baed6", "s-"), (50, "#9ecae1", "^-")]:
        ax.plot(range(2, 15), np.histogram(offset[final_rank[:k]], bins)[0] / k, fmt,
                color=col, label=f"top {k}")
    ax.set_xticks(range(2, 15))
    ax.set_xlabel("offset: measurement pair minus injection pair\n"
                  "(2 or 14 = right next to the injection, 8 = opposite side)")
    ax.set_ylabel("share of channels")
    ax.set_title("Near or far from the injection?")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(out, "fig10_channels_geometry.png"), dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="How many and which measurement channels are needed (RFE).")
    parser.add_argument("--data", default=DATA)
    parser.add_argument("--out", default="results")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()

    x_all, y, rep, _ = load_inflation(args.data)
    useful = x_all.std(0) > 0
    x = x_all[:, useful]
    n = x.shape[1]
    inj, meas, offset = channel_names(useful)
    print(f"Loaded {len(y)} frames x {n} channels\n")

    print("[1] Error vs number of channels (ranking made inside each split)")
    res, fold_rankings = error_curve(x, y, rep)
    with open(os.path.join(args.out, "table_channels_curve.csv"), "w") as f:
        f.write("n_channels," + ",".join(f"rmse_{m.replace(' ', '_')}_mean,rmse_{m.replace(' ', '_')}_std"
                                         for m in res) + "\n")
        for i, k in enumerate(KS):
            f.write(f"{k}," + ",".join(f"{res[m][i].mean():.3f},{res[m][i].std():.3f}" for m in res) + "\n")
    fig_curve(res, args.out)

    print("[2] Final ranking with all 3 repetitions (only to draw the map, not for the score)")
    final_rank = rank_channels(x, y, rep)["RFE"]
    position = np.empty(n, int)
    position[final_rank] = np.arange(1, n + 1)
    with open(os.path.join(args.out, "table_channels_ranking.csv"), "w") as f:
        f.write("rank,injection_pair,measurement_pair,offset,picked_in_top20_of_how_many_splits\n")
        chosen20 = times_chosen(fold_rankings, 20, n)
        for c in final_rank:
            f.write(f"{position[c]},{inj[c]},{meas[c]},{offset[c]},{chosen20[c]}\n")
    fig_map(final_rank, fold_rankings, useful, args.out)
    fig_geometry(final_rank, useful, args.out)

    lines = ["", "=" * 70, "SUMMARY (RMSE on the held-out repetition, mean of 3 splits)", "=" * 70]
    lines.append(f"{'channels':>9} | {'RFE':>6} | {'Ridge wt':>8} | {'random':>6}")
    for i, k in enumerate(KS):
        lines.append(f"{k:>9} | {res['RFE'][i].mean():6.2f} | {res['Ridge weight'][i].mean():8.2f} | "
                     f"{res['Random'][i].mean():6.2f}")
    full = res["RFE"][-1].mean()
    enough = next(k for i, k in enumerate(KS) if res["RFE"][i].mean() <= 1.1 * full)
    lines.append(f"\n-> With RFE, {enough} channels are within 10% of the error with all 208 "
                 f"({res['RFE'][KS.index(enough)].mean():.2f} vs {full:.2f} kPa).")
    lines.append("\nStability across the 3 training splits (are the same channels picked?):")
    for k in [10, 20, 50]:
        jac, in_all = stability(fold_rankings, k)
        lines.append(f"  top {k:2d}: overlap (Jaccard) {jac:.2f}, {in_all} channels picked in all 3 splits")
    top = final_rank[:20]
    lines.append("\nTop 20 channels with all data (injection pair i -> measurement pair j, offset):")
    lines.append("  " + ", ".join(f"{inj[c]}->{meas[c]} ({offset[c]})" for c in top[:10]))
    lines.append("  " + ", ".join(f"{inj[c]}->{meas[c]} ({offset[c]})" for c in top[10:]))
    near = np.isin(offset[top], [2, 3, 13, 14]).mean()
    near_all = np.isin(offset, [2, 3, 13, 14]).mean()
    lines.append(f"  {near:.0%} of the top 20 are measured right next to the injection "
                 f"(offset 2, 3, 13 or 14), vs {near_all:.0%} of all channels.")
    use = np.zeros(16)
    for i, j in zip(inj[top], meas[top]):
        for e in {i, i % 16 + 1, j, j % 16 + 1}:
            use[e - 1] += 1
    busiest = np.argsort(-use)[:4] + 1
    lines.append(f"  Electrodes used most by the top 20: {sorted(busiest.tolist())} "
                 f"(each touched by {int(np.sort(use)[-4])} to {int(use.max())} of the 20 channels, "
                 f"even spread would be 5).")
    lines.append(f"\nDone in {time.time() - t0:.0f}s. Figures and tables are in {args.out}/")
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(args.out, "channels_summary.txt"), "w") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
