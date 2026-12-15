"""
Train/test splits that avoid data leakage

With a random split, the model sees frames of every recording during training and the score is too optimistic
We therefore split along time or along whole recordings

Every function returns / yields (train_idx, test_idx) as integer index arrays,
directly usable with sklearn (`cross_val_score(..., cv=list(splitter))`) or
with `EITDataset.subset`
"""

from __future__ import annotations

import numpy as np

from .data_loader import EITDataset


def _recording_length(ds: EITDataset) -> np.ndarray:
    """Length (last frame index + 1) of the recording of every frame

    Based on frame_idx rather than on a frame count, so the splits stay correct
    on a subset (ex inner CV on the first 80 % of each recording)
    """
    last = np.zeros(ds.recording.max() + 1, dtype=int)
    np.maximum.at(last, ds.recording, ds.frame_idx)
    return last[ds.recording] + 1


def temporal_holdout(ds: EITDataset, test_frac: float = 0.2, gap: int = 5):
    """Last `test_frac` of every recording -> test, the rest -> train

    `gap` frames just before the test part are dropped from training, as a margin
    between the two parts
    """
    n_per_rec = _recording_length(ds)
    cut = np.floor(n_per_rec * (1 - test_frac)).astype(int)
    test = ds.frame_idx >= cut
    train = ds.frame_idx < cut - gap
    return np.where(train)[0], np.where(test)[0]


def temporal_block_cv(ds: EITDataset, n_blocks: int = 5, gap: int = 5):
    """K-fold over time blocks: fold b tests on block b of EVERY recording

    Frames closer than `gap` to the test block are removed from training
    ("purging") -> used for model selection and hyperparam tuning
    """
    n_per_rec = _recording_length(ds)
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
    """Leave out one whole `ds.group` at a time

    * inflation: group = repetition -> leave-one-repetition-out
    * bending:   group = recording (one per distance) -> leave-one-distance-out,
      i.e. "can the model interpolate a distance it has never seen?"
    """
    for g in np.unique(ds.group):
        test = ds.group == g
        yield np.where(~test)[0], np.where(test)[0]


def describe_split(ds: EITDataset, train_idx, test_idx) -> str:
    """Small text summary"""
    return (f"train {len(train_idx)} frames / test {len(test_idx)} frames | "
            f"test targets {np.unique(ds.y[test_idx]).tolist()} | "
            f"overlap {len(np.intersect1d(train_idx, test_idx))}")
