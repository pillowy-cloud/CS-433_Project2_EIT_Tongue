"""
Exploration figures (saved in figures/). Run from the repo root:
    python scripts/explore_data.py
"""

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data_loader import load_bending, load_classification, load_inflation  # noqa: E402
from src.preprocessing import ZERO_CHANNELS, build_features  # noqa: E402

FIG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures")
TEXT, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e7e7e7"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
DIVERGING = LinearSegmentedColormap.from_list("div", ["#1757ac", "#84b9f3", "#ededed", "#f7a77c", "#c4501b"])

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": TEXT, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
})


def fig_gesture_maps():
    """Mean frame of each gesture minus mean 'rest' frame, as 16x16 (injection x pair) maps."""
    ds = load_classification()
    means = np.array([ds.X[ds.y == c].mean(0) for c in range(len(ds.class_names))])
    rest = means[0]
    rel = np.where(rest != 0, (means - rest) / np.where(rest != 0, rest, 1), np.nan)
    rel[:, ZERO_CHANNELS] = np.nan
    vmax = np.nanpercentile(np.abs(rel[1:]), 99)
    fig, axes = plt.subplots(2, 4, figsize=(9, 4.8), constrained_layout=True)
    for c, ax in enumerate(axes.flat):
        im = ax.imshow(rel[c].reshape(16, 16), cmap=DIVERGING, vmin=-vmax, vmax=vmax)
        ax.set_title(ds.class_names[c], color=TEXT)
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    axes[0, 0].set_ylabel("current injection"); axes[1, 0].set_xlabel("measurement pair")
    cb = fig.colorbar(im, ax=axes, shrink=0.8)
    cb.set_label("relative change vs rest  (V − V_rest) / V_rest")
    fig.suptitle("Task 1 – mean EIT signature of each gesture (grey cells = always-zero channels)", color=TEXT)
    fig.savefig(os.path.join(FIG_DIR, "task1_gesture_maps.png"), dpi=200)
    plt.close(fig)


def fig_task2_response():
    """Distance between a recording's mean frame and its baseline, against the target.

    We average the frames first (removes frame-to-frame noise), then take the
    L2 norm of (mean frame - baseline) over the 208 useful channels.
    """
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.6), constrained_layout=True)
    for direction, color in [("up", BLUE), ("down", ORANGE)]:
        ds = load_bending(direction)
        F = build_features(ds, baseline="diff")
        score = np.array([np.linalg.norm(F[ds.recording == r].mean(0)) for r in range(len(ds.files))])
        target = np.array([ds.y[ds.recording == r][0] for r in range(len(ds.files))])
        unload = np.array([ds.meta["phase"][ds.recording == r][0] == "unloading" for r in range(len(ds.files))])
        a1.plot(target[~unload], score[~unload], "-o", color=color, lw=2, ms=6)
        a1.plot(target[unload], score[unload], "D", color=color, ms=8, mfc="white", mew=2)
        a1.annotate(f"bending {direction}", (target[~unload][-1], score[~unload][-1]),
                    xytext=(-6, 6), textcoords="offset points", ha="right", color=TEXT)
    a1.plot([], [], "D", color=MUTED, mfc="white", mew=2, label="'00' file: back to 0 cm after 6 cm")
    a1.legend(frameon=False, loc="upper left")
    a1.set_xlabel("tendon distance (cm)"); a1.set_ylabel("‖ mean frame − baseline ‖  (V)")
    a1.set_title("Bending", color=TEXT)

    ds = load_inflation()
    F = build_features(ds, baseline="diff")
    for rep, color in zip([1, 2, 3], [BLUE, ORANGE, AQUA]):
        recs = np.unique(ds.recording[ds.meta["repetition"] == rep])
        p = [ds.y[ds.recording == r][0] for r in recs]
        s = [np.linalg.norm(F[ds.recording == r].mean(0)) for r in recs]
        a2.plot(p, s, "-o", color=color, lw=2, ms=6, label=f"repetition {rep}")
    a2.legend(frameon=False, loc="upper left")
    a2.set_xlabel("pressure (kPa)"); a2.set_title("Inflation", color=TEXT)
    fig.suptitle("Task 2 – how far the (averaged) EIT signal moves away from the baseline", color=TEXT)
    fig.savefig(os.path.join(FIG_DIR, "task2_signal_vs_target.png"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(FIG_DIR, exist_ok=True)
    fig_gesture_maps()
    fig_task2_response()
    print(f"figures saved in {FIG_DIR}")
