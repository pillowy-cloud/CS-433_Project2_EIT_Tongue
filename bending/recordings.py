"""Loading and preprocessing of the continuous recordings (hysteresis and repeatability, Dec. 2026)."""

import numpy as np
import pandas as pd

from helpers import parse_values


def read_recording(folder, useful):
    """Read one recording folder.

    Returns a dict with the frame times, delta V on the useful channels, the motor angle and
    the pressure interpolated at each frame time, and the table of programmed steps.
    """
    times, frames, baseline = [], [], None
    for line in (folder / "eit.txt").read_text().splitlines():
        if line.startswith("# BASELINE"):
            baseline = np.array(parse_values(line.split("): ", 1)[1]))
        elif line.startswith("#") or not line.strip():
            continue
        else:
            parts = line.split("\t")
            times.append(float(parts[0]))
            frames.append(parse_values(parts[3]))
    t, v = np.array(times), np.array(frames)
    assert np.all(v[:, ~useful] == 0) and np.all(baseline[~useful] == 0)

    motor = pd.read_csv(folder / "motor.csv")
    pressure = pd.read_csv(folder / "pressure.csv")
    events = pd.read_csv(folder / "events.csv")
    steps = events[events.event.str.startswith("loop")].reset_index(drop=True)
    steps["cycle"] = steps.event.str.extract(r"loop (\d+)", expand=False).astype(int)
    steps["step"] = steps.event.str.extract(r"step (\d+)", expand=False).astype(int)
    steps["kind"] = steps.event.str.extract(r": (\w+) ", expand=False)
    steps["target"] = steps.event.str.extract(r'"deg": ([-\d.]+)', expand=False).astype(float)
    steps["end"] = np.append(steps.time_s.values[1:], t[-1] + 1)

    return {
        "t": t,
        "delta": (v - baseline)[:, useful],
        "angle": np.interp(t, motor.time_s, motor.deg_from_origin),
        "kpa": np.interp(t, pressure.time_s, pressure.kpa),
        "steps": steps,
    }


def find_plateaus(rec, tolerance_deg=1.0, settle_s=0.3, min_frames=5):
    """One plateau per motor step: the frames where the motor has stopped at its final angle.

    The branch is +1 if the commanded angle went up to reach the plateau and -1 if it went down;
    a repeated command keeps the branch of the previous plateau.
    """
    rows = []
    for _, step in rec["steps"].iterrows():
        if step.kind != "motor":
            continue
        inside = np.where((rec["t"] >= step.time_s) & (rec["t"] < step.end))[0]
        final = np.median(rec["angle"][inside[-5:]])
        stopped = inside[np.abs(rec["angle"][inside] - final) < tolerance_deg]
        if len(stopped) == 0:
            continue
        stopped = stopped[rec["t"][stopped] >= rec["t"][stopped[0]] + settle_s]
        if len(stopped) < min_frames:
            continue
        rows.append({
            "cycle": step.cycle,
            "step": step.step,
            "target": step.target,
            "angle": np.median(rec["angle"][stopped]),
            "start": stopped[0],
            "stop": stopped[-1] + 1,
            "n": len(stopped),
            "t_mid": rec["t"][stopped].mean(),
        })
    plateaus = pd.DataFrame(rows)
    change = np.sign(np.diff(plateaus.target.values, prepend=plateaus.target.values[0]))
    branch = []
    for c in change:
        branch.append(int(c) if c != 0 else (branch[-1] if branch else 1))
    plateaus["branch"] = branch
    return plateaus


def previous_rest(plateaus):
    """Index of the last 0 deg plateau before each plateau (itself if it is at 0 deg)."""
    last, out = 0, []
    for i, target in enumerate(plateaus.target.values):
        if target == 0:
            last = i
        out.append(last)
    return np.array(out)


def plateau_means(rec, plateaus):
    """Mean delta V map of every plateau."""
    return np.array([rec["delta"][p.start:p.stop].mean(axis=0) for p in plateaus.itertuples()])


def correct_drift(rec, plateaus):
    """Remove the slow drift cycle by cycle.

    Inside each cycle the reference goes linearly in time from the first to the last 0 deg rest of
    that cycle and is subtracted from every plateau frame. This uses the rest at the end of the cycle,
    so it is not causal. Returns the corrected frames and a table describing each frame.
    """
    means = plateau_means(rec, plateaus)
    blocks, info = [], []
    for cycle in plateaus.cycle.unique():
        in_cycle = np.where(plateaus.cycle.values == cycle)[0]
        rests = in_cycle[plateaus.target.values[in_cycle] == 0]
        i0, i1 = rests[0], rests[-1]
        t0, t1 = plateaus.t_mid[i0], plateaus.t_mid[i1]
        for i in in_cycle:
            p = plateaus.iloc[i]
            start, stop = int(p.start), int(p.stop)
            t = rec["t"][start:stop]
            w = ((t - t0) / (t1 - t0))[:, None]
            blocks.append(rec["delta"][start:stop] - ((1 - w) * means[i0] + w * means[i1]))
            info.append(pd.DataFrame({
                "plateau": i,
                "cycle": cycle,
                "step": int(p.step),
                "target": p.target,
                "branch": int(p.branch),
                "angle": rec["angle"][start:stop],
                "t": t,
            }))
    return np.vstack(blocks), pd.concat(info, ignore_index=True)


def equivalent_degrees(x, info):
    """Project each corrected frame on the bending pattern (+270 minus -270) and calibrate it in degrees."""
    pattern = x[info.target.values == 270].mean(axis=0) - x[info.target.values == -270].mean(axis=0)
    a = x @ pattern / (pattern @ pattern)
    a_pos, a_neg = a[info.target.values == 270].mean(), a[info.target.values == -270].mean()
    deg_pos = info.angle[info.target == 270].mean()
    deg_neg = info.angle[info.target == -270].mean()
    return deg_neg + (a - a_neg) * (deg_pos - deg_neg) / (a_pos - a_neg)
