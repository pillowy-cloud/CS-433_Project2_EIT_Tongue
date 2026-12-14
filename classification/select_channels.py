"""Which channels separate the gestures, and how many of them the final model needs

Channels are ranked by their Fisher score (between-gesture variance / within-gesture variance),
computed on the development frames only -> the final model is trained on the k best channels
and scored on the held-out test frames
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score

import helpers
from helpers import channel_name, grid_map, load_data, save_figure, save_table
from models import final_model

ks = [1, 2, 4, 8, 16, 32, 64, 128, 208]


def fisher_scores(x, y):
    """Per-channel Fisher score: high when the channel changes between gestures much more than its noise."""
    classes = np.unique(y)
    overall = x.mean(axis=0)
    between = sum((y == c).sum() * (x[y == c].mean(axis=0) - overall) ** 2 for c in classes)
    within = sum(((x[y == c] - x[y == c].mean(axis=0)) ** 2).sum(axis=0) for c in classes)
    return between / np.maximum(within, 1e-12)


def channel_analysis(data):
    x, y, dev, test = data["x"], data["y"], data["dev"], data["test"]
    scores = fisher_scores(x[dev], y[dev])
    order = np.argsort(scores)[::-1]
    save_table(pd.DataFrame({"rank": np.arange(1, 209), "channel": [channel_name(j) for j in order],
                             "fisher_score": scores[order]}).set_index("rank").head(20), "channels_ranking")

    acc = []
    for k in ks:
        cols = order[:k]
        pred = clone(final_model()).fit(x[dev][:, cols], y[dev]).predict(x[test][:, cols])
        acc.append(accuracy_score(y[test], pred))
    save_table(pd.DataFrame({"channels_kept": ks, "test_accuracy": acc}).set_index("channels_kept"), "channels_curve")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True, gridspec_kw={"width_ratios": [1, 1.3]})
    im = grid_map(axes[0], scores, vmin=0, cmap="Blues")
    axes[0].set_title("Fisher score per channel (grey = always 0)")
    fig.colorbar(im, ax=axes[0], shrink=0.85, label="between / within-gesture variance")
    axes[1].plot(ks, acc, "-o", color="tab:blue")
    axes[1].set_xscale("log", base=2)
    axes[1].set_xticks(ks, [str(k) for k in ks])
    axes[1].minorticks_off()
    axes[1].set_ylim(0, 1.02)
    axes[1].set_xlabel("number of channels kept (highest Fisher scores)")
    axes[1].set_ylabel("accuracy on the held-out test frames")
    axes[1].set_title("Final model (LDA) with fewer channels")
    axes[1].grid(alpha=0.3)
    save_figure(fig, "channels")


if __name__ == "__main__":
    np.random.seed(helpers.seed)
    channel_analysis(load_data())
