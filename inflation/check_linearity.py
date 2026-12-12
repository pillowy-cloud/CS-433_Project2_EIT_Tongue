import argparse
import os
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from common import DATA, channel_names, load_inflation

REP_COLORS = {1: "#1f77b4", 2: "#ff7f0e", 3: "#2ca02c"}


def fit_poly(pressures, means, deg):
    """Fit a polynomial in pressure with one offset per repetition; return R2, coefs, residuals."""
    n_rep, n_p = means.shape
    powers = np.vstack([np.vander(pressures, deg + 1)[:, :-1]] * n_rep)
    offsets = np.kron(np.eye(n_rep), np.ones((n_p, 1)))
    design = np.hstack([powers, offsets])
    target = means.ravel()
    coef, *_ = np.linalg.lstsq(design, target, rcond=None)
    res = (target - design @ coef).reshape(n_rep, n_p)
    centred = means - means.mean(1, keepdims=True)
    r2 = 1 - (res ** 2).sum() / (centred ** 2).sum()
    return r2, coef, res


def file_stats(x, y, rep):
    """Mean and std of every channel per file, shape reps x pressures x channels."""
    pressures = np.unique(y)
    reps = np.unique(rep)
    means = np.array([[x[(rep == r) & (y == p)].mean(0) for p in pressures] for r in reps])
    stds = np.array([[x[(rep == r) & (y == p)].std(0) for p in pressures] for r in reps])
    return pressures, reps, means, stds


def per_channel(pressures, means, stds):
    """R2 of line and curve, bend and change/noise ratio for every channel."""
    n = means.shape[2]
    r2_lin, r2_quad, curv, snr = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    span = pressures[-1] - pressures[0]
    for c in range(n):
        r2_lin[c], cl, _ = fit_poly(pressures, means[:, :, c], 1)
        r2_quad[c], cq, _ = fit_poly(pressures, means[:, :, c], 2)
        change = cl[0] * span
        # gap between curve and line in the middle, as a share of the total change
        mid_gap = cq[0] * span ** 2 / 4
        curv[c] = -mid_gap / change if change != 0 else 0
        snr[c] = abs(change) / stds[:, :, c].mean()
    return r2_lin, r2_quad, curv, snr


def fig_top_channels(pressures, reps, means, stds, top, names, r2_lin, r2_quad, out):
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    pp = np.linspace(pressures[0], pressures[-1], 100)
    for ax, c in zip(axes.ravel(), top):
        _, cl, _ = fit_poly(pressures, means[:, :, c], 1)
        _, cq, _ = fit_poly(pressures, means[:, :, c], 2)
        for k, r in enumerate(reps):
            ax.errorbar(pressures + (k - 1) * 0.4, means[k, :, c] * 1e3, yerr=stds[k, :, c] * 1e3,
                        fmt="o", color=REP_COLORS[r], ms=5, capsize=3,
                        label=f"repetition {r}")
            ax.plot(pp, (cl[0] * pp + cl[1 + k]) * 1e3, "-", color=REP_COLORS[r], lw=1.2)
            ax.plot(pp, (cq[0] * pp ** 2 + cq[1] * pp + cq[2 + k]) * 1e3, ":",
                    color=REP_COLORS[r], lw=1.2)
        ax.set_title(f"channel {names[c]}\nR² line {r2_lin[c]:.3f}  |  R² curve {r2_quad[c]:.3f}",
                     fontsize=10)
        ax.set_xlabel("pressure (kPa)")
        ax.set_ylabel("voltage (mV, avg ± 1 std of 100 frames)")
        ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("The 6 channels that react most to pressure: solid = straight line, "
                 "dotted = curve (quadratic)", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig17_linearity_top_channels.png"), dpi=150)
    plt.close(fig)


def fig_residuals(pressures, reps, means, stds, top, names, out):
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5), sharey=True)
    for ax, c in zip(axes.ravel(), top):
        _, cl, res = fit_poly(pressures, means[:, :, c], 1)
        change = abs(cl[0] * (pressures[-1] - pressures[0]))
        noise = stds[:, :, c].mean() / change * 100
        ax.axhspan(-noise, noise, color="0.85", label="± 1 std frame noise")
        ax.axhline(0, color="k", lw=0.8)
        for k, r in enumerate(reps):
            ax.plot(pressures, res[k] / change * 100, "o-", color=REP_COLORS[r], label=f"repetition {r}")
        ax.plot(pressures, res.mean(0) / change * 100, "k--", lw=2, label="average of 3")
        ax.set_title(f"channel {names[c]}", fontsize=10)
        ax.set_xlabel("pressure (kPa)")
        ax.grid(alpha=0.3)
    for ax in axes[:, 0]:
        ax.set_ylabel("miss of the straight line\n(% of the total 0→25 kPa change)")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("What the straight line misses. Flat around 0 = linear; "
                 "a U or ∩ shape = the response bends", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig18_linearity_residuals.png"), dpi=150)
    plt.close(fig)


def fig_all_channels(r2_lin, r2_quad, curv, snr, out, thr):
    resp = snr > thr
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    ax = axes[0]
    ax.scatter(r2_lin[~resp], r2_quad[~resp], s=10, c="0.7",
               label=f"weak channels (change < {thr}× noise)")
    sc = ax.scatter(r2_lin[resp], r2_quad[resp], s=18, c=np.log10(snr[resp]), cmap="viridis",
                    label="channels that react")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("R² straight line")
    ax.set_ylabel("R² curve (quadratic)")
    ax.set_title("Each dot = 1 channel. On the dashed line =\nthe curve adds nothing")
    fig.colorbar(sc, ax=ax, label="log10(change / noise)")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.3)

    ax = axes[1]
    share = r2_lin[resp] / r2_quad[resp] * 100
    ax.hist(share, bins=np.arange(50, 101, 2.5), color="#1f77b4", edgecolor="w")
    ax.axvline(np.median(share), color="k", ls="--", label=f"median {np.median(share):.1f}%")
    ax.set_xlabel("share explained by the straight line\n(R² line / R² curve, %)")
    ax.set_ylabel("number of channels")
    ax.set_title(f"{resp.sum()} channels that react to pressure")
    ax.legend()

    ax = axes[2]
    ax.hist(curv[resp] * 100, bins=25, color="#ff7f0e", edgecolor="w")
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("bend: gap between curve and line at 12.5 kPa\n"
                  "(% of the total change; >0 = change speeds up)")
    ax.set_ylabel("number of channels")
    ax.set_title("Direction and size of the bend")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig19_linearity_all_channels.png"), dpi=150)
    plt.close(fig)


def add_squares(x):
    return np.hstack([x, x ** 2])


def make_models():
    alphas = np.logspace(-3, 4, 30)
    return {
        "Ridge (straight line)": lambda: make_pipeline(StandardScaler(), RidgeCV(alphas=alphas)),
        "Ridge + squared voltages": lambda: make_pipeline(
            StandardScaler(), FunctionTransformer(add_squares), StandardScaler(),
            RidgeCV(alphas=alphas)),
        "Kernel ridge (curved, RBF)": "krr",
    }


def fit_predict(maker, x_tr, y_tr, r_tr, x_te):
    if maker == "krr":
        model = GridSearchCV(
            make_pipeline(StandardScaler(), KernelRidge(kernel="rbf")),
            {"kernelridge__alpha": [1e-3, 1e-2, 1e-1, 1],
             "kernelridge__gamma": [1e-4, 3e-4, 1e-3, 3e-3]},
            cv=GroupKFold(2), scoring="neg_root_mean_squared_error", n_jobs=-1)
        model.fit(x_tr, y_tr, groups=r_tr)
    else:
        model = maker().fit(x_tr, y_tr)
    return np.ravel(model.predict(x_te))


def check_models(x, y, rep, out):
    """Linear vs curved models, leave-one-repetition-out, bias and RMSE per pressure."""
    pressures = np.unique(y)
    preds = {}
    for name, maker in make_models().items():
        pred = np.zeros_like(y)
        for r in np.unique(rep):
            te = rep == r
            pred[te] = fit_predict(maker, x[~te], y[~te], rep[~te], x[te])
        preds[name] = pred
    colors = ["#1f77b4", "#d62728", "#2ca02c"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    ax = axes[0]
    for k, (name, pred) in enumerate(preds.items()):
        m = np.array([pred[y == p].mean() for p in pressures])
        s = np.array([pred[y == p].std() for p in pressures])
        ax.errorbar(pressures + (k - 1) * 0.35, m - pressures, yerr=s, fmt="o-", color=colors[k],
                    capsize=3, label=name)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("true pressure (kPa)")
    ax.set_ylabel("average prediction minus truth (kPa)\n(bars = ± 1 std over frames)")
    ax.set_title("Bias per pressure on the held-out repetition.\n"
                 "A linear model on a bent response would show a U / ∩ here")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    ax = axes[1]
    w = 0.27
    lines = []
    for k, (name, pred) in enumerate(preds.items()):
        e = np.array([np.sqrt(np.mean((pred[y == p] - p) ** 2)) for p in pressures])
        total = np.sqrt(np.mean((pred - y) ** 2))
        ax.bar(pressures + (k - 1) * w * 5, e, width=w * 5, color=colors[k], label=f"{name}: {total:.2f}")
        lines.append((name, total, e))
    ax.set_xticks(pressures)
    ax.set_xlabel("true pressure (kPa)")
    ax.set_ylabel("RMSE (kPa)")
    ax.set_title("Error per pressure level (legend: overall RMSE)")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig20_linearity_models.png"), dpi=150)
    plt.close(fig)
    return lines, preds


def check_one_number(x, y, rep, out):
    """Squeeze all channels into one PCA or PLS score and compare line vs curve."""
    xs = StandardScaler().fit_transform(x)
    pc1 = PCA(1, random_state=0).fit_transform(xs)[:, 0]
    pls1 = PLSRegression(1).fit(xs, y).transform(xs)[:, 0]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    out_r2 = {}
    for ax, score, title in [(axes[0], pc1, "PCA component 1 (ignores pressure)"),
                             (axes[1], pls1, "PLS component 1 (best single combination)")]:
        if np.corrcoef(score, y)[0, 1] < 0:
            score = -score
        pressures = np.unique(y)
        r2s = []
        for deg in (1, 2):
            c = np.polyfit(y, score, deg)
            res = score - np.polyval(c, y)
            r2s.append(1 - res.var() / score.var())
        for r in np.unique(rep):
            sel = rep == r
            jitter = (r - 2) * 0.35
            ax.scatter(y[sel] + jitter + np.random.default_rng(0).normal(0, 0.08, sel.sum()),
                       score[sel], s=3, alpha=0.3, color=REP_COLORS[r])
            ax.plot(pressures + jitter, [score[sel & (y == p)].mean() for p in pressures], "o",
                    color=REP_COLORS[r], mec="k", label=f"repetition {r} (average)")
        c = np.polyfit(y, score, 1)
        ax.plot(pressures, np.polyval(c, pressures), "k-", label="straight line")
        ax.set_title(f"{title}\nR² line {r2s[0]:.3f}  |  R² curve {r2s[1]:.3f}", fontsize=10)
        ax.set_xlabel("pressure (kPa)")
        ax.set_ylabel("score (all 208 channels combined)")
        ax.grid(alpha=0.3)
        out_r2[title] = r2s
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig21_linearity_one_number.png"), dpi=150)
    plt.close(fig)
    return out_r2


def main():
    parser = argparse.ArgumentParser(description="Is the voltage-pressure relationship linear? (fig17-fig21)")
    parser.add_argument("--data", default=DATA)
    parser.add_argument("--out", default="results")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()

    x_all, y, rep, _ = load_inflation(args.data)
    useful = x_all.std(0) > 0
    x = x_all[:, useful]
    inj, meas, _ = channel_names(useful)
    names = [f"{i}->{m}" for i, m in zip(inj, meas)]
    print(f"Loaded {len(y)} frames x {x.shape[1]} channels")

    pressures, reps, means, stds = file_stats(x, y, rep)
    r2_lin, r2_quad, curv, snr = per_channel(pressures, means, stds)
    thr = 3  # a channel reacts if its 0-25 kPa change is more than 3x its frame noise
    resp = snr > thr
    top = np.argsort(-snr)[:6]

    print("[1-2] top channels + residuals")
    fig_top_channels(pressures, reps, means, stds, top, names, r2_lin, r2_quad, args.out)
    fig_residuals(pressures, reps, means, stds, top, names, args.out)
    print("[3] all channels")
    fig_all_channels(r2_lin, r2_quad, curv, snr, args.out, thr)
    print("[4] models per pressure level (~1 min)")
    model_lines, _ = check_models(x, y, rep, args.out)
    print("[5] one-number summaries")
    one = check_one_number(x, y, rep, args.out)

    share = r2_lin[resp] / r2_quad[resp]
    lines = ["=" * 70, "IS THE VOLTAGE-PRESSURE RELATIONSHIP LINEAR?", "=" * 70]
    lines.append("\nTop 6 channels (largest change vs noise), fit on the 18 file averages:")
    lines.append("  channel | change/noise | R2 line | R2 curve | bend at 12.5 kPa (% of change)")
    for c in top:
        lines.append(f"  {names[c]:>7} | {snr[c]:12.1f} | {r2_lin[c]:7.3f} | {r2_quad[c]:8.3f} "
                     f"| {curv[c] * 100:+6.1f}%")
    lines.append(f"\nAll channels: {resp.sum()} of {len(snr)} react to pressure (change > {thr}x noise).")
    lines.append(f"  For those, the straight line explains a median of {np.median(share):.1%} of what "
                 f"the curve explains (R2 line median {np.median(r2_lin[resp]):.3f}, "
                 f"curve {np.median(r2_quad[resp]):.3f}).")
    lines.append(f"  Median bend: {np.median(curv[resp]) * 100:+.1f}% of the total change; "
                 f"{(curv[resp] > 0).mean():.0%} of channels bend the same way "
                 f"(change speeds up at high pressure).")
    lines.append("\nModels, leave-one-repetition-out RMSE (kPa) overall and per pressure 0,5,...,25:")
    for name, total, e in model_lines:
        lines.append(f"  {name:28s} {total:.2f}   " + " ".join(f"{v:.2f}" for v in e))
    lines.append("\nAll 208 channels squeezed into one number:")
    for title, (a, b) in one.items():
        lines.append(f"  {title:45s} R2 line {a:.3f}, R2 curve {b:.3f}")
    lines.append(f"\nDone in {time.time() - t0:.0f}s. Figures fig17-fig21 are in {args.out}/")
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(args.out, "linearity_summary.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
