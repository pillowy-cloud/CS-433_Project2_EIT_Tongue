"""Settings, data loading and small plotting / saving helpers used by all classification scripts."""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
repo_dir = root.parent
sys.path.insert(0, str(repo_dir))  # shared loader and splits in ../src

from src.data_loader import load_classification  # noqa: E402
from src.preprocessing import USEFUL_CHANNELS, build_features  # noqa: E402
from src.splits import temporal_block_cv, temporal_holdout  # noqa: E402

data_dir = repo_dir / "data" / "MLdata-20261121"
figures_dir = root / "results" / "figures"
tables_dir = root / "results" / "tables"

seed = 0
n_folds = 5        # temporal block CV folds on the development frames
gap = 5            # frames dropped between training and test parts (a safety margin; consecutive frames are not correlated)
test_frac = 0.2    # last 20 % of every recording = held-out test frames, used once

# Same useful-channel mask as the other parts: 48 channels are zero in every frame
useful = np.zeros(256, dtype=bool)
useful[USEFUL_CHANNELS] = True


def load_data():
    """Load the 8 gesture recordings.

    Returns a dict with x (800 x 208 raw voltages, dead channels removed), y (gesture 0-7),
    the EITDataset (recording id, frame index, ...), the class names and the development / test indices.
    """
    ds = load_classification(str(data_dir))
    dev, test = temporal_holdout(ds, test_frac=test_frac, gap=gap)
    return {"x": build_features(ds), "y": ds.y, "ds": ds, "classes": ds.class_names, "dev": dev, "test": test}


def inner_cv(data):
    """Temporal block CV folds on the development frames (indices relative to data['dev'])."""
    return list(temporal_block_cv(data["ds"].subset(data["dev"]), n_blocks=n_folds, gap=gap))


def channel_name(j):
    """Name of useful channel j as I<injection>-M<measurement pair>, both counted from 1 (as in bending/)."""
    k = np.where(useful)[0][j]
    return f"I{k // 16 + 1}-M{k % 16 + 1}"


def to_grid(values):
    """Put 208 channel values back on the 16 x 16 injection/measurement grid (NaN for dead channels)."""
    grid = np.full(256, np.nan)
    grid[useful] = values
    return grid.reshape(16, 16)


def grid_map(ax, values, vmin=None, vmax=None, cmap="RdBu_r", show_ylabel=True):
    """Draw 208 channel values as a 16 x 16 map (dead channels in grey), same layout as bending/."""
    cm = plt.get_cmap(cmap).copy()
    cm.set_bad("lightgrey")
    im = ax.imshow(to_grid(values), cmap=cm, vmin=vmin, vmax=vmax)
    ticks = [0, 3, 7, 11, 15]
    ax.set_xticks(ticks, [t + 1 for t in ticks])
    ax.set_yticks(ticks, [t + 1 for t in ticks])
    ax.set_xlabel("measurement pair")
    if show_ylabel:
        ax.set_ylabel("injection pair")
    return im


def save_figure(fig, name):
    """Save a figure in results/figures and close it."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(figures_dir / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_table(df, name, index=True, decimals=3):
    """Write a table to results/tables/<name>.csv and print it."""
    tables_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(tables_dir / f"{name}.csv", index=index)
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(f"\n{name}\n{df.round(decimals)}")


def save_best_params(params):
    """Store the tuned hyper-parameters of every model (written by compare_models.py)."""
    tables_dir.mkdir(parents=True, exist_ok=True)
    (tables_dir / "best_params.json").write_text(json.dumps(params, indent=2))


def load_best_params():
    """Tuned hyper-parameters written by compare_models.py."""
    path = tables_dir / "best_params.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found, run compare_models.py first")
    return json.loads(path.read_text())
