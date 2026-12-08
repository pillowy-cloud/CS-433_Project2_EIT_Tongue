"""
Train/test splits that avoid data leakage.

Why not a random split? Consecutive frames of a recording are almost identical,
and each recording is ONE continuous measurement session. With a random split,
the test frames have near-copies in the training set, so the score mostly
measures "can the model recognise this recording" rather than "can it
generalise". We therefore split along time or along whole recordings.

Every function returns / yields (train_idx, test_idx) as integer index arrays,
directly usable with sklearn (`cross_val_score(..., cv=list(splitter))`) or
with `EITDataset.subset`.
"""

from __future__ import annotations

import numpy as np

from .data_loader import EITDataset


def temporal_holdout(ds: EITDataset, test_frac: float = 0.2, gap: int = 5):
    """Last `test_frac` of every recording -> test, the rest -> train.

    `gap` frames just before the test part are dropped from training (they are
    too similar to the first test frames). Use this for the final reported score.
    """
    n_per_rec = np.bincount(ds.recording)[ds.recording]
    cut = np.floor(n_per_rec * (1 - test_frac)).astype(int)
    test = ds.frame_idx >= cut
    train = ds.frame_idx < cut - gap
    return np.where(train)[0], np.where(test)[0]


def temporal_block_cv(ds: EITDataset, n_blocks: int = 5, gap: int = 5):
    """K-fold over time blocks: fold b tests on block b of EVERY recording.

    Frames closer than `gap` to the test block are removed from training
    ("purging"). Use this for model selection / hyperparameter tuning.
    """
    n_per_rec = np.bincount(ds.recording)[ds.recording]
    block = np.minimum((ds.frame_idx * n_blocks) // n_per_rec, n_blocks - 1)
    for b in range(n_blocks):
        test = block == b
        # distance (in frames) of each frame to the test block of its recording
        start = np.ceil(b * n_per_rec / n_blocks).astype(int)
        stop = np.ceil((b + 1) * n_per_rec / n_blocks).astype(int)  # exclusive
        dist = np.maximum(start - ds.frame_idx, ds.frame_idx - (stop - 1))
        train = (~test) & (dist > gap)
        yield np.where(train)[0], np.where(test)[0]


def leave_one_group_out(ds: EITDataset):
    """Leave out one whole `ds.group` at a time.

    * inflation: group = repetition -> leave-one-repetition-out (the most honest test:
      a full new measurement session with its own baseline).
    * bending:   group = recording (one per distance) -> leave-one-distance-out,
      i.e. "can the model interpolate a distance it has never seen?".
    """
    for g in np.unique(ds.group):
        test = ds.group == g
        yield np.where(~test)[0], np.where(test)[0]


def describe_split(ds: EITDataset, train_idx, test_idx) -> str:
    """Small text summary, handy to check a split by eye."""
    return (f"train {len(train_idx)} frames / test {len(test_idx)} frames | "
            f"test targets {np.unique(ds.y[test_idx]).tolist()} | "
            f"overlap {len(np.intersect1d(train_idx, test_idx))}")
