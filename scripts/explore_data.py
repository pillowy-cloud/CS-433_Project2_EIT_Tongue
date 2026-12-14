"""
Overview figure of the task 2 data (saved in figures/). Run from the repo root:
    python scripts/explore_data.py

The detailed exploration of each part is in classification/explore_data.py,
bending/explore_data.py and inflation/.
"""

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data_loader import load_bending, load_inflation  # noqa: E402
from src.preprocessing import build_features  # noqa: E402

FIG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures")
DIRECTION_COLORS = {"up": "tab:blue", "down": "tab:orange"}  # same colours as bending/


def recording_response(ds):
    """Target and ||mean frame - baseline|| (208 useful channels, V) of every recording."""
    F = build_features(ds, baseline="diff")
    recs = np.unique(ds.recording)
    target = np.array([ds.y[ds.recording == r][0] for r in recs])
    response = np.array([np.linalg.norm(F[ds.recording == r].mean(0)) for r in recs])
    return recs, target, response


def fig_task2_response():
    """Distance between a recording's mean frame and its baseline, against the target.

    Averaging the frames first removes the frame-to-frame noise.
    """
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8), constrained_layout=True)
    for direction, color in DIRECTION_COLORS.items():
        ds = load_bending(direction)
        recs, target, response = recording_response(ds)
        unload = np.array([ds.meta["phase"][ds.recording == r][0] == "unloading" for r in recs])
        a1.plot(target[~unload], response[~unload], "-o", color=color, label=f"bending {direction}")
        a1.plot(target[unload], response[unload], "D", color=color, mfc="white", ms=7)
    a1.plot([], [], "D", color="grey", mfc="white", label="'00' file: back to 0 cm after 6 cm")
    a1.set_xlabel("tendon distance (cm)")
    a1.set_ylabel("||mean frame - baseline|| (V)")
    a1.set_title("Bending")
    a1.grid(alpha=0.3)
    a1.legend()

    ds = load_inflation()
    recs, target, response = recording_response(ds)
    rep = np.array([ds.meta["repetition"][ds.recording == r][0] for r in recs])
    for k, r in enumerate(np.unique(rep)):
        a2.plot(target[rep == r], response[rep == r], "-o", color=f"C{k}", label=f"repetition {r}")
    a2.set_xlabel("pressure (kPa)")
    a2.set_title("Inflation")
    a2.grid(alpha=0.3)
    a2.legend()
    fig.savefig(os.path.join(FIG_DIR, "task2_signal_vs_target.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(FIG_DIR, exist_ok=True)
    fig_task2_response()
    print(f"figure saved in {FIG_DIR}")
