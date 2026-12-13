"""Exploratory analysis of the static bending data: channels, noise, mean maps and correlations.

This script uses all levels (0-6 cm) on purpose, to show the flat region below 2 cm.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

import helpers
from helpers import channel_name, colors, grid_map, load_static_data, save_figure, save_table, select

names = helpers.direction_names


def spearman_per_channel(x, y):
    """Spearman correlation between every column of x and y."""
    xr = rankdata(x, axis=0)
    yr = rankdata(y)
    xr = (xr - xr.mean(0)) / xr.std(0)
    yr = (yr - yr.mean()) / yr.std()
    return (xr * yr[:, None]).mean(0)


def main():
    data = load_static_data()
    meta, useful = data["meta"], data["useful"]

    sessions = meta.groupby(["direction", "baseline_time", "is_00"], sort=False).agg(
        files=("file", "nunique"), frames=("frame", "size"))
    save_table(sessions, "sessions")

    diff = data["raw"] - data["baseline"]
    mean_gap = np.abs(data["summary"][:, 0] - diff.mean(axis=1)).max()
    median_gap = np.abs(data["summary"][:, 1] - np.median(diff, axis=1)).max()
    print(f"\nmax |mean_diff - mean(V - B)| = {mean_gap:.1e}, max |median_diff - median(V - B)| = {median_gap:.1e}")
    print(f"dead channels: {(~useful).sum()}, useful channels: {useful.sum()}")

    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow((~useful).reshape(16, 16), cmap="Greys", vmin=0, vmax=2)
    ax.set_xticks(range(16), range(1, 17), fontsize=7)
    ax.set_yticks(range(16), range(1, 17), fontsize=7)
    ax.set(xlabel="measurement pair", ylabel="injection pair", title="Channels that are always zero (grey)")
    save_figure(fig, "eda_dead_channels")

    file_id = (meta.direction + "/" + meta.file).values
    noise = pd.DataFrame(data["delta"]).groupby(file_id).std().mean().values
    rows = []
    for d in helpers.static_folders:
        x, y, _ = select(data, d)
        level_means = pd.DataFrame(x).groupby(y).mean()
        snr = ((level_means.max() - level_means.min()) / noise).values
        top = np.argsort(snr)[::-1][:5]
        rows.append({"direction": names[d], "snr_median": np.median(snr), "snr_max": snr.max(),
                     "channels_snr_above_1": int((snr > 1).sum()),
                     "top_channels": ", ".join(channel_name(j, useful) for j in top)})
    save_table(pd.DataFrame(rows).set_index("direction"), "eda_snr")

    means = {}
    for d in helpers.static_folders:
        x, y, _ = select(data, d)
        means[d] = pd.DataFrame(x).groupby(y).mean()
    vmax = np.percentile(np.abs(np.vstack([m.values for m in means.values()])), 99)
    fig, axes = plt.subplots(2, 7, figsize=(15, 4.8), constrained_layout=True)
    for r, d in enumerate(helpers.static_folders):
        for c, level in enumerate(means[d].index):
            im = grid_map(axes[r, c], means[d].loc[level].values, useful, vmax=vmax, show_ylabel=(c == 0))
            axes[r, c].set_title(f"{names[d]}, {level:g} cm", fontsize=8)
    fig.colorbar(im, ax=axes, shrink=0.7, label="mean dV")
    save_figure(fig, "eda_mean_maps")

    noise_floor = np.sqrt((noise ** 2).mean() * 2 / 100)
    fig, ax = plt.subplots(figsize=(6, 4))
    for d in helpers.static_folders:
        rms = np.sqrt((means[d] ** 2).mean(axis=1))
        ax.plot(rms.index, rms.values, "-o", color=colors[d], label=names[d])
    ax.axhline(noise_floor, ls="--", color="grey", label="noise only")
    ax.axvspan(-0.3, helpers.min_level_cm, color="grey", alpha=0.15, label="excluded from the models")
    ax.set(xlabel="Tendon displacement (cm)", ylabel="RMS of mean dV map", ylim=(0, None),
           title="Global response vs tendon displacement")
    ax.grid(alpha=0.3)
    ax.legend()
    save_figure(fig, "eda_global_response")

    fig, axes = plt.subplots(1, 2, figsize=(9, 4), constrained_layout=True)
    for ax, d in zip(axes, helpers.static_folders):
        x, y, _ = select(data, d)
        rho = spearman_per_channel(x, y)
        im = grid_map(ax, rho, useful, vmax=1, show_ylabel=(d == "up"))
        ax.set_title(names[d])
        top = np.argsort(-np.abs(rho))[:5]
        print(f"{names[d]}: |rho| > 0.5 in {(np.abs(rho) > 0.5).sum()} channels, top: "
              + ", ".join(f"{channel_name(j, useful)} ({rho[j]:+.2f})" for j in top))
    fig.colorbar(im, ax=axes, shrink=0.85, label="Spearman correlation with displacement")
    save_figure(fig, "eda_spearman_maps")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    for ax, d in zip(axes, helpers.static_folders):
        x, y, _ = select(data, d)
        z_input = StandardScaler().fit_transform(x)
        pca = PCA(n_components=2, random_state=helpers.seed).fit(z_input)
        z = pca.transform(z_input)
        sc = ax.scatter(z[:, 0], z[:, 1], c=y, cmap="viridis", s=8)
        ev = 100 * pca.explained_variance_ratio_
        ax.set(xlabel=f"PC1 ({ev[0]:.1f}%)", ylabel=f"PC2 ({ev[1]:.1f}%)", title=names[d])
        fig.colorbar(sc, ax=ax, label="displacement (cm)")
    save_figure(fig, "eda_pca")


if __name__ == "__main__":
    main()
