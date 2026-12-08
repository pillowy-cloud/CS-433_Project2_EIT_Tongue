"""
Data loading for the CREATE lab EIT soft-robotic tongue dataset (MLdata-20261121).

Every loader returns an `EITDataset` holding *raw* frames (no preprocessing),
plus all the metadata needed to build leakage-free train/test splits.

File formats (checked on the 2026-11-21 data):

* 01-classification/<label>_<name>.txt
    100 lines, one frame per line: 256 comma-separated values (trailing comma).
    One file = one gesture = one continuous recording.

* 02-bending-up-angle/<d>.txt, 03-bending-down-angle/<d>.txt
    2 header lines starting with '#':
        '# COLUMNS: mean_diff  median_diff  v1,...,v256'
        '# BASELINE (B, mean of 100 samples, taken <date>): b1,...,b256'
    then 100 lines: mean_diff <TAB> median_diff <TAB> v1, ..., v256,
    <d> = tendon distance in cm (0..6). '00' is a second 0 cm recording made
    AFTER 6 cm (file timestamps), i.e. the tongue returning to rest
    -> useful for hysteresis. We label it distance=0, phase='unloading'.

* 04-inflation/<rep>-<kPa>.txt
    same format as bending; <rep> = repetition (1..3), <kPa> = pressure (0..25).
    Each repetition has its own baseline.

Measurement k (1..256) belongs to injection ceil(k/16) and measurement pair
((k-1) mod 16)+1, so a frame can be reshaped to (16 injections, 16 pairs).
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from glob import glob

import numpy as np

N_MEAS = 256
DEFAULT_DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "data", "MLdata-20261121")

CLASSIFICATION_DIR = "01-classification"
BENDING_UP_DIR = "02-bending-up-angle"
BENDING_DOWN_DIR = "03-bending-down-angle"
INFLATION_DIR = "04-inflation"


@dataclass
class EITDataset:
    """Container for one task. All arrays have length n_frames along axis 0.

    X           (n, 256) raw voltages, exactly as in the files
    y           (n,)     target: class index (task 1), distance in cm or pressure in kPa (task 2)
    recording   (n,)     id of the file the frame comes from (0..n_files-1)
    frame_idx   (n,)     position of the frame inside its recording (0..99) -> time order
    group       (n,)     group used for cross-validation:
                         repetition (inflation), recording (otherwise)
    baseline    (n, 256) baseline of the frame's recording (NaN for task 1, no baseline given)
    extra       (n, 2)   mean_diff, median_diff given by the lab (NaN for task 1). Not used as features.
    meta        dict     other per-frame info (e.g. 'direction', 'phase', 'repetition')
    class_names list     task 1 only: class names ordered by class index
    files       list     file path of each recording id
    """
    X: np.ndarray
    y: np.ndarray
    recording: np.ndarray
    frame_idx: np.ndarray
    group: np.ndarray
    baseline: np.ndarray
    extra: np.ndarray
    meta: dict = field(default_factory=dict)
    class_names: list | None = None
    files: list = field(default_factory=list)

    def __len__(self):
        return len(self.y)

    def subset(self, idx):
        """Return a new EITDataset with only the frames `idx` (bool mask or indices)."""
        return EITDataset(
            X=self.X[idx], y=self.y[idx], recording=self.recording[idx],
            frame_idx=self.frame_idx[idx], group=self.group[idx],
            baseline=self.baseline[idx], extra=self.extra[idx],
            meta={k: v[idx] for k, v in self.meta.items()},
            class_names=self.class_names, files=self.files,
        )

    def summary(self):
        lines = [f"{len(self)} frames, {len(self.files)} recordings, X shape {self.X.shape}",
                 f"targets: {np.unique(self.y).tolist()}"]
        if self.class_names:
            lines.append(f"classes: {self.class_names}")
        for k, v in self.meta.items():
            lines.append(f"{k}: {np.unique(v).tolist()}")
        return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Low-level file readers
# --------------------------------------------------------------------------- #
def _parse_values(text: str) -> np.ndarray:
    vals = np.array([float(v) for v in text.strip().rstrip(",").split(",")])
    if vals.size != N_MEAS:
        raise ValueError(f"expected {N_MEAS} values, got {vals.size}")
    return vals


def read_classification_file(path: str) -> np.ndarray:
    """Read a task-1 file -> (n_frames, 256)."""
    with open(path) as f:
        frames = [_parse_values(line) for line in f if line.strip()]
    return np.vstack(frames)


def read_regression_file(path: str):
    """Read a task-2 file -> frames (n, 256), extra (n, 2) [mean_diff, median_diff], baseline (256,)."""
    frames, extra, baseline = [], [], None
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            if line.startswith("#"):
                if line.startswith("# BASELINE"):
                    baseline = _parse_values(line.split("):", 1)[1])
                continue
            parts = line.strip().split("\t")
            if len(parts) != 3:
                raise ValueError(f"{path}: expected 'mean<TAB>median<TAB>values', got {len(parts)} fields")
            extra.append([float(parts[0]), float(parts[1])])
            frames.append(_parse_values(parts[2]))
    if baseline is None:
        raise ValueError(f"{path}: no '# BASELINE' line found")
    frames = np.vstack(frames)
    extra = np.array(extra)
    # sanity check: mean_diff column really is mean(frame - baseline)
    if not np.allclose((frames - baseline).mean(axis=1), extra[:, 0], atol=1e-6):
        raise ValueError(f"{path}: mean_diff column does not match the frames - check the format")
    return frames, extra, baseline


# --------------------------------------------------------------------------- #
# Task loaders
# --------------------------------------------------------------------------- #
def _assemble(blocks, **kwargs):
    """Concatenate per-recording blocks into one EITDataset."""
    cat = lambda key: np.concatenate([b[key] for b in blocks])
    meta_keys = blocks[0]["meta"].keys()
    return EITDataset(
        X=cat("X"), y=cat("y"), recording=cat("recording"), frame_idx=cat("frame_idx"),
        group=cat("group"), baseline=cat("baseline"), extra=cat("extra"),
        meta={k: np.concatenate([b["meta"][k] for b in blocks]) for k in meta_keys},
        files=[b["file"] for b in blocks], **kwargs,
    )


def _block(rec_id, file, X, y, group, baseline=None, extra=None, **meta):
    n = len(X)
    return dict(
        file=file, X=X, y=np.full(n, y), recording=np.full(n, rec_id), frame_idx=np.arange(n),
        group=np.full(n, group),
        baseline=np.tile(baseline, (n, 1)) if baseline is not None else np.full((n, N_MEAS), np.nan),
        extra=extra if extra is not None else np.full((n, 2), np.nan),
        meta={k: np.full(n, v) for k, v in meta.items()},
    )


def load_classification(data_dir: str = DEFAULT_DATA_DIR) -> EITDataset:
    """Task 1: 8 gestures. y = class index taken from the file name prefix ('3_bendingleft' -> 3)."""
    files = sorted(glob(os.path.join(data_dir, CLASSIFICATION_DIR, "*.txt")),
                   key=lambda p: int(os.path.basename(p).split("_")[0]))
    if not files:
        raise FileNotFoundError(f"no files in {os.path.join(data_dir, CLASSIFICATION_DIR)}")
    blocks, names = [], []
    for rec_id, path in enumerate(files):
        label, name = os.path.basename(path)[:-4].split("_", 1)
        names.append(name)
        blocks.append(_block(rec_id, path, read_classification_file(path), y=int(label), group=rec_id))
    return _assemble(blocks, class_names=names)


def load_bending(direction: str = "up", data_dir: str = DEFAULT_DATA_DIR) -> EITDataset:
    """Task 2 bending. direction in {'up', 'down', 'both'}. y = tendon distance (cm).

    meta['direction']: 'up' / 'down'
    meta['phase']:     'loading' (0 -> 6 cm sweep) or 'unloading' (the '00' file, back at 0 cm)
    """
    if direction == "both":
        up, down = load_bending("up", data_dir), load_bending("down", data_dir)
        down.recording = down.recording + len(up.files)
        down.group = down.group + len(up.files)
        return _concat(up, down)
    sub = {"up": BENDING_UP_DIR, "down": BENDING_DOWN_DIR}[direction]
    files = sorted(glob(os.path.join(data_dir, sub, "*.txt")),
                   key=lambda p: (os.path.basename(p) == "00.txt", int(os.path.basename(p)[:-4])))
    if not files:
        raise FileNotFoundError(f"no files in {os.path.join(data_dir, sub)}")
    blocks = []
    for rec_id, path in enumerate(files):
        stem = os.path.basename(path)[:-4]
        X, extra, base = read_regression_file(path)
        blocks.append(_block(rec_id, path, X, y=float(int(stem)), group=rec_id, baseline=base, extra=extra,
                             direction=direction, phase="unloading" if stem == "00" else "loading"))
    return _assemble(blocks)


def load_inflation(data_dir: str = DEFAULT_DATA_DIR) -> EITDataset:
    """Task 2 inflation. y = pressure (kPa). group = repetition (1..3) -> leave-one-repetition-out."""
    files = sorted(glob(os.path.join(data_dir, INFLATION_DIR, "*.txt")))
    if not files:
        raise FileNotFoundError(f"no files in {os.path.join(data_dir, INFLATION_DIR)}")
    blocks = []
    for rec_id, path in enumerate(files):
        m = re.fullmatch(r"(\d+)-(\d+)", os.path.basename(path)[:-4])
        rep, kpa = int(m.group(1)), float(m.group(2))
        X, extra, base = read_regression_file(path)
        blocks.append(_block(rec_id, path, X, y=kpa, group=rep, baseline=base, extra=extra, repetition=rep))
    return _assemble(blocks)


def _concat(a: EITDataset, b: EITDataset) -> EITDataset:
    return EITDataset(
        X=np.vstack([a.X, b.X]), y=np.concatenate([a.y, b.y]),
        recording=np.concatenate([a.recording, b.recording]),
        frame_idx=np.concatenate([a.frame_idx, b.frame_idx]),
        group=np.concatenate([a.group, b.group]),
        baseline=np.vstack([a.baseline, b.baseline]), extra=np.vstack([a.extra, b.extra]),
        meta={k: np.concatenate([a.meta[k], b.meta[k]]) for k in a.meta},
        files=a.files + b.files,
    )


if __name__ == "__main__":
    # Quick self-check: python -m src.data_loader
    for name, loader in [("classification", load_classification),
                         ("bending up", lambda: load_bending("up")),
                         ("bending down", lambda: load_bending("down")),
                         ("inflation", load_inflation)]:
        print(f"== {name}\n{loader().summary()}\n")
