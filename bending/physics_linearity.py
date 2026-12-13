"""Why linear models work: per-channel linearity and the rank of the bending response.

Linearised EIT gives dV ~ J * dsigma. If the conductivity change grows in proportion to the tendon
displacement d, then dV ~ d * s for a fixed pattern s. We test the two consequences:
every responsive channel is a straight line in d, and the level maps share one dominant pattern.
The fits use 2-6 cm; the 0 and 1 cm maps are only shown and used as reference.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import helpers
from evaluation import poly_r2
from helpers import channel_name, colors, load_static_data, save_figure, save_table, select

names = helpers.direction_names


def level_means(data):
    """Mean map of each level (7 x 208), frame-to-frame noise per channel and channels with a clear change."""
    means, clear = {}, {}
    for d in helpers.static_folders:
        x, y, _ = select(data, d)
        means[d] = np.array([x[y == v].mean(axis=0) for v in range(7)])
        noise = np.mean([x[y == v].std(axis=0) for v in range(7)], axis=0)
        change = means[d][6] - means[d][0]
        clear[d] = np.where(np.abs(change) > 5 * noise * np.sqrt(2 / 100))[0]
    return means, clear


def channel_linearity(data, means, clear):
    """R2 of a line and of a parabola on 2-6 cm for every channel with a clear change."""
    levels = np.arange(2, 7.0)
    useful = data["useful"]
    rows, r2_all = [], {}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
    for ax, d in zip(axes[:2], helpers.static_folders):
        m, ch = means[d], clear[d]
        change = m[6] - m[0]
        r2_line = np.array([poly_r2(levels, m[2:, j], 1) for j in ch])
        r2_quad = np.array([poly_r2(levels, m[2:, j], 2) for j in ch])
        r2_all[d] = r2_line
        strongest = ch[np.argsort(-np.abs(change[ch]))][:8]
        curves = np.array([(m[:, j] - m[0, j]) / change[j] for j in strongest])
        for c in curves:
            ax.plot(range(7), c, color=colors[d], alpha=0.3, lw=1)
        mean_curve = curves.mean(axis=0)
        a, b = np.polyfit(levels, mean_curve[2:], 1)
        ax.plot(range(7), mean_curve, "o", color=colors[d], label="mean of the 8 strongest channels")
        ax.plot([1.5, 6.3], [a * 1.5 + b, a * 6.3 + b], "k--", lw=1, label="line fitted on 2-6 cm")
        ax.axvspan(-0.3, 2, color="grey", alpha=0.15)
        ax.set(xlabel="Tendon displacement (cm)", ylabel="Normalised change (0 at 0 cm, 1 at 6 cm)",
               title=f"{names[d]}: 8 strongest channels")
        ax.grid(alpha=0.3)
        ax.legend(loc="upper left", fontsize=8)
        rows.append({"direction": names[d], "clear_channels": len(ch), "median_r2_line": np.median(r2_line),
                     "pct_r2_above_0.9": 100 * np.mean(r2_line > 0.9),
                     "median_r2_gain_parabola": np.median(r2_quad - r2_line),
                     "strongest": ", ".join(channel_name(j, useful) for j in strongest[:4])})
    for d in helpers.static_folders:
        axes[2].hist(np.clip(r2_all[d], 0, 1), bins=np.linspace(0, 1, 21), color=colors[d], alpha=0.6, label=names[d])
    axes[2].set(xlabel="R2 of a line on 2-6 cm (one value per channel)", ylabel="Number of channels",
                title="Linearity of the responsive channels")
    axes[2].legend(loc="upper left")
    save_figure(fig, "channel_linearity")
    save_table(pd.DataFrame(rows).set_index("direction"), "channel_linearity")


def response_rank(means):
    """Share of the change explained by each SVD component and the cosine similarity with the 6 cm map."""
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), constrained_layout=True)
    for k, d in enumerate(helpers.static_folders):
        change = means[d][1:] - means[d][0]
        var = np.linalg.svd(change, compute_uv=False) ** 2
        var = var / var.sum()
        var_26 = np.linalg.svd(change[1:], compute_uv=False) ** 2
        var_26 = var_26 / var_26.sum()
        cos = [change[i] @ change[-1] / (np.linalg.norm(change[i]) * np.linalg.norm(change[-1])) for i in range(6)]
        axes[0].bar(np.arange(1, 7) + (k - 0.5) * 0.38, 100 * var, width=0.38, color=colors[d], label=names[d])
        axes[1].plot(range(1, 7), cos, "-o", color=colors[d], label=names[d])
        rows.append({"direction": names[d], "first_component_pct": 100 * var[0], "second_component_pct": 100 * var[1],
                     "first_component_2_6cm_pct": 100 * var_26[0],
                     **{f"cosine_{v}cm_vs_6cm": cos[v - 1] for v in range(1, 6)}})
    axes[0].set(xlabel="Component", ylabel="Share of the change explained (%)", title="SVD of the level changes")
    axes[1].set(xlabel="Tendon displacement (cm)", ylabel="Cosine similarity with the 6 cm map",
                title="Does the pattern keep its shape?", ylim=(0, 1.05))
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend()
    save_figure(fig, "response_rank")
    save_table(pd.DataFrame(rows).set_index("direction"), "response_rank")


def main():
    data = load_static_data()
    means, clear = level_means(data)
    channel_linearity(data, means, clear)
    response_rank(means)


if __name__ == "__main__":
    main()
