"""Exploration of the gesture recordings: mean map of every gesture, drift inside a recording, PCA."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

import helpers
from helpers import grid_map, load_data, save_figure, save_table


def mean_maps(data):
    """Relative change of the mean frame of every gesture with respect to the mean 'rest' frame."""
    x, y, classes = data["x"], data["y"], data["classes"]
    means = np.array([x[y == c].mean(axis=0) for c in range(len(classes))])
    rel = (means - means[0]) / means[0]
    vmax = np.percentile(np.abs(rel[1:]), 99)
    fig, axes = plt.subplots(2, 4, figsize=(12, 6.2), constrained_layout=True)
    for c, ax in enumerate(axes.flat):
        im = grid_map(ax, rel[c], vmin=-vmax, vmax=vmax, show_ylabel=c % 4 == 0)
        ax.set_title(classes[c])
        if c < 4:
            ax.set_xlabel("")
    fig.colorbar(im, ax=axes, shrink=0.7, label="(V - V_rest) / V_rest")
    save_figure(fig, "eda_mean_maps")


def separation_vs_drift(data):
    """Distance between gesture means compared with the drift inside one recording (first vs last 10 frames)."""
    x, y, frame, classes = data["x"], data["y"], data["ds"].frame_idx, data["classes"]
    rest = x[y == 0].mean(axis=0)
    rows = []
    for c, name in enumerate(classes):
        xc, fc = x[y == c], frame[y == c]
        rows.append({"gesture": name,
                     "distance_to_rest": np.linalg.norm(xc.mean(axis=0) - rest),
                     "drift_first_vs_last_10_frames": np.linalg.norm(xc[fc < 10].mean(axis=0) - xc[fc >= 90].mean(axis=0)),
                     "frame_noise_std": xc.std(axis=0).mean()})
    save_table(pd.DataFrame(rows).set_index("gesture"), "separation_vs_drift", decimals=4)


def pca_plot(data):
    """First two principal components of the standardised frames, coloured by gesture."""
    z = PCA(2, random_state=helpers.seed).fit(StandardScaler().fit_transform(data["x"]))
    pcs = z.transform(StandardScaler().fit_transform(data["x"]))
    fig, ax = plt.subplots(figsize=(6.5, 4.8), constrained_layout=True)
    for c, name in enumerate(data["classes"]):
        sel = data["y"] == c
        ax.scatter(pcs[sel, 0], pcs[sel, 1], s=8, color=f"C{c}", label=name)
    ax.set_xlabel(f"PC1 ({100 * z.explained_variance_ratio_[0]:.0f}% of variance)")
    ax.set_ylabel(f"PC2 ({100 * z.explained_variance_ratio_[1]:.0f}% of variance)")
    ax.set_title("Gesture frames, first two principal components")
    ax.legend(fontsize=8, markerscale=2, bbox_to_anchor=(1.02, 1), loc="upper left")
    ax.grid(alpha=0.3)
    save_figure(fig, "eda_pca")


if __name__ == "__main__":
    data = load_data()
    mean_maps(data)
    separation_vs_drift(data)
    pca_plot(data)
