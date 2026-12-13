"""Settings, data loading and small plotting / saving helpers used by all scripts."""

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
data_dir = root.parent / "data" / "MLdata-20261121"
models_dir = root / "models"
figures_dir = root / "results" / "figures"
tables_dir = root / "results" / "tables"

seed = 42

static_folders = {"up": "02-bending-up-angle", "down": "03-bending-down-angle"}
direction_names = {"up": "Bending up", "down": "Bending down"}
ridge_alphas = np.logspace(-1, 4, 11)

# Below 2 cm the sensor cannot tell the levels apart (detection limit, see sensor_characterisation.py),
# so the models are trained and evaluated on 2-6 cm only. Set to 0 to use every level.
min_level_cm = 2.0

hysteresis_dir = data_dir / "06-hysteresis"
hysteresis_recordings = {
    "45a": "45degree_20261209_165410",
    "45b": "45degree_20261209_170243",
    "90": "90degree_20261209_170832",
}
repeatability_dir = data_dir / "07-repeatability" / "high force_20261208_150742_20261209_172033"
recording_names = {
    "45a": "45 deg steps, run 1",
    "45b": "45 deg steps, run 2",
    "90": "90 deg steps",
    "rep": "repeatability, 20 cycles",
}
full_scale_deg = 540.0

colors = {"up": "tab:blue", "down": "tab:orange"}
branch_colors = {1: "tab:green", -1: "tab:purple"}
branch_names = {1: "angle increasing", -1: "angle decreasing"}


def parse_values(text):
    """Parse a comma separated list of numbers, ignoring the trailing empty entry."""
    return [float(v) for v in text.split(",") if v.strip()]


def read_static_file(path):
    """Read one bending file.

    Returns the frames (n x 256), the baseline (256), the baseline timestamp and the
    two summary columns stored by the acquisition software (mean_diff, median_diff).
    """
    baseline, taken_at, frames, summary = None, None, [], []
    for line in Path(path).read_text().splitlines():
        if line.startswith("# BASELINE"):
            taken_at = re.search(r"taken ([^)]+)\)", line).group(1)
            baseline = np.array(parse_values(line.split("):", 1)[1]))
        elif line.startswith("#") or not line.strip():
            continue
        else:
            mean_diff, median_diff, values = line.strip().split("\t")
            summary.append((float(mean_diff), float(median_diff)))
            frames.append(parse_values(values))
    frames = np.array(frames)
    assert baseline is not None and baseline.shape == (256,) and frames.shape[1] == 256, path
    return frames, baseline, taken_at, np.array(summary)


def load_static_data():
    """Load the bending up and bending down folders.

    Returns a dict with delta (V - B on the 208 useful channels), raw frames, baselines, the summary
    columns, a table with one row per frame (meta) and the mask of useful channels.
    """
    tables, frames, baselines, summaries = [], [], [], []
    for direction, folder in static_folders.items():
        for path in sorted((data_dir / folder).glob("*.txt")):
            x, b, taken_at, summary = read_static_file(path)
            is_00 = path.stem == "00"
            tables.append(pd.DataFrame({
                "direction": direction,
                "file": path.name,
                "level_cm": 0.0 if is_00 else float(path.stem),
                "is_00": is_00,
                "baseline_time": taken_at,
                "frame": np.arange(len(x)),
            }))
            frames.append(x)
            baselines.append(np.tile(b, (len(x), 1)))
            summaries.append(summary)
    raw, baseline = np.vstack(frames), np.vstack(baselines)
    useful = ~(np.all(raw == 0, axis=0) & np.all(baseline == 0, axis=0))
    return {
        "delta": (raw - baseline)[:, useful],
        "raw": raw,
        "baseline": baseline,
        "summary": np.vstack(summaries),
        "meta": pd.concat(tables, ignore_index=True),
        "useful": useful,
    }


def select(data, direction, file_00=False, min_level=0.0):
    """Return (x, y, meta) for one direction: the levels from min_level to 6 cm, or only the extra 00 file."""
    meta = data["meta"]
    mask = ((meta.direction == direction) & (meta.is_00 == file_00) & (meta.level_cm >= min_level)).values
    return data["delta"][mask], meta.level_cm.values[mask], meta[mask].reset_index(drop=True)


def select_for_models(data, direction):
    """Frames of one direction restricted to the levels used by the models (min_level_cm to 6 cm)."""
    return select(data, direction, min_level=min_level_cm)


def change_from_rest(data, direction):
    """Mean map at 5-6 cm minus the mean map at 0 cm of the same session (removes the session offset)."""
    x, y, _ = select(data, direction)
    return x[y >= 5].mean(axis=0) - x[y == 0].mean(axis=0)


def channel_name(j, useful):
    """Name of useful channel j as I<injection>-M<measurement pair>, both counted from 1."""
    k = np.where(useful)[0][j]
    return f"I{k // 16 + 1}-M{k % 16 + 1}"


def to_grid(values, useful):
    """Put 208 channel values back on the 16 x 16 injection/measurement grid (NaN for dead channels)."""
    grid = np.full(256, np.nan)
    grid[useful] = values
    return grid.reshape(16, 16)


def grid_map(ax, values, useful, vmax=None, cmap="RdBu_r", show_ylabel=True):
    """Draw 208 channel values as a 16 x 16 map (dead channels in grey)."""
    cm = plt.get_cmap(cmap).copy()
    cm.set_bad("lightgrey")
    vmin = None if vmax is None else -vmax
    im = ax.imshow(to_grid(values, useful), cmap=cm, vmin=vmin, vmax=vmax)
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


def save_predictions(predictions):
    """Store the leave-one-level-out predictions of every model (one csv per direction)."""
    tables_dir.mkdir(parents=True, exist_ok=True)
    for direction, preds in predictions.items():
        pd.DataFrame(preds).to_csv(tables_dir / f"predictions_{direction}.csv", index=False)


def load_predictions():
    """Load the predictions written by compare_models.py."""
    out = {}
    for direction in static_folders:
        path = tables_dir / f"predictions_{direction}.csv"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found, run compare_models.py first")
        df = pd.read_csv(path)
        out[direction] = {c: df[c].values for c in df.columns}
    return out
