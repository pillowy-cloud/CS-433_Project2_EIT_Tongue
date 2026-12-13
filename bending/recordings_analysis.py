"""Continuous recordings (Dec. 2026): drift, drift correction, hysteresis and repeatability."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import helpers
from evaluation import poly_r2
from helpers import (branch_colors, branch_names, change_from_rest, channel_name, load_static_data, save_figure,
                     save_table)
from recordings import (correct_drift, equivalent_degrees, find_plateaus, plateau_means, previous_rest,
                        read_recording)

rec_names = helpers.recording_names


def load_all(useful):
    """Read the three hysteresis recordings and the repeatability recording, with their plateaus."""
    recs = {}
    for k, folder in helpers.hysteresis_recordings.items():
        recs[k] = read_recording(helpers.hysteresis_dir / folder, useful)
    recs["rep"] = read_recording(helpers.repeatability_dir, useful)
    return recs, {k: find_plateaus(r) for k, r in recs.items()}


def overview(recs, plateaus):
    """Frame rate, number of plateaus and the angles actually reached by the motor."""
    rows = []
    for k, r in recs.items():
        p = plateaus[k]
        rows.append({"recording": rec_names[k], "duration_s": r["t"][-1], "frames": len(r["t"]),
                     "frames_per_second": 1 / np.median(np.diff(r["t"])), "cycles": r["steps"].cycle.nunique(),
                     "plateaus": len(p), "max_pressure_kpa": r["kpa"].max(),
                     "angle_at_plus_270": p.angle[p.target == 270].mean(),
                     "angle_at_minus_270": p.angle[p.target == -270].mean()})
    save_table(pd.DataFrame(rows).set_index("recording"), "recordings_overview", decimals=1)


def side_matching(data, recs, plateaus):
    """Correlate the change at +-270 deg with the November bending up / down changes."""
    nov = {d: change_from_rest(data, d) for d in helpers.static_folders}
    rows = []
    for k in helpers.hysteresis_recordings:
        p = plateaus[k]
        means, rest = plateau_means(recs[k], p), previous_rest(p)
        side = {}
        for target in (270, -270):
            idx = np.where(p.target.values == target)[0]
            side[target] = np.mean([means[i] - means[rest[i]] for i in idx], axis=0)
            rows.append({"recording": rec_names[k], "side": f"{target:+d} deg",
                         "corr_with_nov_up": np.corrcoef(side[target], nov["up"])[0, 1],
                         "corr_with_nov_down": np.corrcoef(side[target], nov["down"])[0, 1],
                         "corr_plus_vs_minus": np.corrcoef(side[270], side[-270])[0, 1] if target == -270 else np.nan})
    save_table(pd.DataFrame(rows).set_index(["recording", "side"]), "side_matching", decimals=2)


def drift(recs, plateaus, clean, drifting, useful):
    """Plot two channels over time and measure the drift of the 0 deg rest against the bending response."""
    r, p = recs["90"], plateaus["90"]
    fig, axes = plt.subplots(3, 1, figsize=(12, 7.5), sharex=True, constrained_layout=True)
    axes[0].plot(r["t"], r["angle"], color="k", lw=1)
    axes[0].set(ylabel="Motor angle (deg)", title="90 deg steps: motor angle and two EIT channels")
    for ax, j in zip(axes[1:], [clean, drifting]):
        ax.plot(r["t"], r["delta"][:, j], lw=0.5, color="grey")
        for q in p.itertuples():
            level = r["delta"][q.start:q.stop, j].mean()
            ax.plot([r["t"][q.start], r["t"][q.stop - 1]], [level, level], color="tab:red", lw=2)
        ax.set_ylabel(f"dV, {channel_name(j, useful)}")
    axes[2].set_xlabel("Time (s)")
    save_figure(fig, "recording_channels_over_time")

    rows = []
    for k in helpers.hysteresis_recordings:
        p = plateaus[k]
        means, rest = plateau_means(recs[k], p), previous_rest(p)
        rests = np.where((p.target.values == 0) & (p.branch.values == 1))[0]
        rest_drift = np.sqrt(((means[rests] - means[rests[0]]) ** 2).mean(axis=1))
        minutes = (p.t_mid.values[rests] - p.t_mid.values[rests[0]]) / 60
        extremes = np.where(np.abs(p.target.values) == 270)[0]
        response = np.mean([np.sqrt(((means[i] - means[rest[i]]) ** 2).mean()) for i in extremes])
        rows.append({"recording": rec_names[k], "minutes_first_to_last_rest": minutes[-1],
                     "rest_drift_end_rms_1e3": 1e3 * rest_drift[-1],
                     "drift_rate_rms_1e3_per_min": 1e3 * np.polyfit(minutes, rest_drift, 1)[0],
                     "response_270_rms_1e3": 1e3 * response, "drift_over_response": rest_drift[-1] / response})
    table = pd.DataFrame(rows).set_index("recording")
    save_table(table, "drift", decimals=2)
    return table


def drift_correction(recs, plateaus, corrected, drifting, useful):
    """Show the drift correction on one channel and how much of it the motor angle explains before and after."""
    r, p = recs["90"], plateaus["90"]
    x, info = corrected["90"]
    before = np.array([r["delta"][q.start:q.stop, drifting].mean() for q in p.itertuples()])
    after = pd.Series(x[:, drifting]).groupby(info.plateau.values).mean().values
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.9), constrained_layout=True)
    for values, label, color in [(before, "before correction", "grey"), (after, "after correction", "tab:red")]:
        axes[0].plot(p.t_mid, values, "-o", ms=4, lw=1, color=color, label=label)
        axes[1].plot(p.angle, values, "o", color=color, label=label)
    name = channel_name(drifting, useful)
    axes[0].set(xlabel="Time (s)", ylabel=f"Plateau mean of dV, {name}", title="Drift correction, 90 deg steps")
    axes[1].set(xlabel="Motor angle (deg)", ylabel=f"Plateau mean of dV, {name}", title="Same plateaus vs motor angle")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend()
    save_figure(fig, "drift_correction")

    rows = []
    for k in helpers.hysteresis_recordings:
        r, p = recs[k], plateaus[k]
        x, info = corrected[k]
        before = np.array([r["delta"][q.start:q.stop, drifting].mean() for q in p.itertuples()])
        after = pd.Series(x[:, drifting]).groupby(info.plateau.values).mean().values
        rows.append({"recording": rec_names[k], "r2_vs_angle_before": poly_r2(p.angle.values, before, 1),
                     "r2_vs_angle_after": poly_r2(p.angle.values, after, 1)})
    save_table(pd.DataFrame(rows).set_index("recording"), "drift_correction", decimals=2)


def hysteresis(corrected, clean, useful):
    """Hysteresis loops of the 1-D output (equivalent degrees) and of one channel, with gap and branch line fits."""
    rows, gaps_all, summaries = [], [], {}
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), constrained_layout=True)
    for col, k in enumerate(helpers.hysteresis_recordings):
        x, info = corrected[k]
        info = info.assign(output=equivalent_degrees(x, info), channel=x[:, clean])
        pp = info.groupby("plateau").agg(cycle=("cycle", "first"), step=("step", "first"), target=("target", "first"),
                                         branch=("branch", "first"), angle=("angle", "mean"),
                                         output=("output", "mean"), channel=("channel", "mean"))
        summaries[k] = pp
        for row, column, label in [(0, "output", "Sensor output (equivalent deg)"),
                                   (1, "channel", f"dV of {channel_name(clean, useful)}, drift-corrected")]:
            ax = axes[row, col]
            for _, c in pp.groupby("cycle"):
                ax.plot(c.angle, c[column], "-", lw=0.7, color="grey", alpha=0.6)
            for b in (1, -1):
                sel = pp.branch == b
                ax.plot(pp.angle[sel], pp[column][sel], "o", ms=4, color=branch_colors[b], label=branch_names[b])
            ax.set(xlabel="Motor angle (deg)", ylabel=label)
            ax.grid(alpha=0.3)
        axes[0, col].plot([-270, 270], [-270, 270], "k:", lw=1, label="output = angle")
        axes[0, col].set_title(rec_names[k])

        gaps = {}
        for target in sorted(set(pp.target) - {270.0, -270.0}):
            down = pp.output[(pp.target == target) & (pp.branch == -1)]
            up = pp.output[(pp.target == target) & (pp.branch == 1)]
            if len(down) and len(up):
                gaps[target] = down.mean() - up.mean()
        gaps_all.append(pd.Series(gaps, name=rec_names[k]))
        largest = max(gaps, key=lambda a: abs(gaps[a]))
        fits = {}
        for b in (1, -1):
            sel = (pp.branch == b).values
            slope, intercept = np.polyfit(pp.angle[sel], pp.output[sel], 1)
            fits[b] = (slope, intercept, poly_r2(pp.angle.values[sel], pp.output.values[sel], 1))
        rows.append({"recording": rec_names[k], "largest_gap_deg": abs(gaps[largest]), "at_angle": largest,
                     "mean_abs_gap_deg": np.mean(np.abs(list(gaps.values()))),
                     "hysteresis_pct_540": 100 * abs(gaps[largest]) / helpers.full_scale_deg,
                     "slope_increasing": fits[1][0], "r2_increasing": fits[1][2],
                     "slope_decreasing": fits[-1][0], "r2_decreasing": fits[-1][2],
                     "offset_between_branches_deg": fits[-1][1] - fits[1][1]})
    axes[0, 0].legend(fontsize=8, loc="upper left")
    save_figure(fig, "hysteresis")
    table = pd.DataFrame(rows).set_index("recording")
    save_table(table, "hysteresis", decimals=2)
    save_table(pd.DataFrame(gaps_all).T.rename_axis("commanded_angle"), "hysteresis_gaps", decimals=0)
    return table, summaries


def cycle_repeatability(corrected, summaries):
    """Amplitude and shape of the +-270 deg response from cycle to cycle, and spread of the 1-D output."""
    rows = []
    for k in helpers.hysteresis_recordings:
        x, info = corrected[k]
        pp = summaries[k]
        maps = np.array([x[info.plateau.values == i].mean(axis=0) for i in pp.index])
        row = {"recording": rec_names[k], "cycles": pp.cycle.nunique()}
        for target in (270, -270):
            resp = maps[(pp.target == target).values]
            pattern = resp.mean(axis=0)
            amp = resp @ pattern / (pattern @ pattern)
            row[f"amplitude_cv_pct_{target:+d}"] = 100 * amp.std()
            row[f"shape_corr_{target:+d}"] = np.median([np.corrcoef(v, pattern)[0, 1] for v in resp])
        spread = pp.groupby("step").output.std()
        row["spread_between_cycles_deg"] = spread.median()
        row["spread_pct_540"] = 100 * spread.median() / helpers.full_scale_deg
        rows.append(row)
    table = pd.DataFrame(rows).set_index("recording")
    save_table(table, "cycle_repeatability", decimals=2)
    return table


def amplitude_and_shape(resp):
    """Mean pattern, amplitude of each repetition along it (mean 1) and shape correlation with it."""
    pattern = resp.mean(axis=0)
    amp = resp @ pattern / (pattern @ pattern)
    shape = np.array([np.corrcoef(v, pattern)[0, 1] for v in resp])
    return pattern, amp, shape


def twenty_cycles(recs, plateaus):
    """Repeatability recording: bend to 270 deg, inflate, vent, go back to 0 deg, twenty times."""
    r, steps, p = recs["rep"], recs["rep"]["steps"], plateaus["rep"]
    t = r["t"]
    bent, inflated, rest, rest_start, rest_end = [], [], [], [], []
    for cycle in sorted(steps.cycle.unique()):
        q = p[(p.cycle == cycle) & (p.target == 270)].iloc[0]
        bent.append(r["delta"][int(q.start):int(q.stop)].mean(axis=0))
        hold = steps[(steps.cycle == cycle) & (steps.kind == "hold")].iloc[0]
        inflated.append(r["delta"][(t >= hold.time_s) & (t < hold.end) & (r["kpa"] > 13.5)].mean(axis=0))
        zero = steps[(steps.cycle == cycle) & (steps.kind == "motor") & (steps.target == 0)].iloc[0]
        rest.append(r["delta"][(t >= zero.time_s + 3) & (t < zero.end)].mean(axis=0))
        rest_start.append(r["delta"][(t >= zero.time_s + 0.5) & (t < zero.time_s + 2)].mean(axis=0))
        rest_end.append(r["delta"][(t >= zero.end - 2) & (t < zero.end)].mean(axis=0))
    bent, inflated, rest, rest_start, rest_end = map(np.array, (bent, inflated, rest, rest_start, rest_end))

    bend_pattern, bend_amp, bend_shape = amplitude_and_shape(bent[1:] - rest[:-1])
    _, infl_amp, infl_shape = amplitude_and_shape(inflated - bent)
    angle_270 = p.angle[p.target == 270].mean()
    to_degrees = lambda v: v @ bend_pattern / (bend_pattern @ bend_pattern) * angle_270
    rest_drift = to_degrees(rest - rest[0])
    settling = to_degrees(rest_end - rest_start)
    rms = lambda v: np.sqrt((v ** 2).mean())
    summary = pd.DataFrame({
        "amplitude_cv_pct": [100 * bend_amp.std(), 100 * infl_amp.std()],
        "median_shape_corr": [np.median(bend_shape), np.median(infl_shape)],
        "rms_1e3": [1e3 * rms(bend_pattern), 1e3 * rms((inflated - bent).mean(axis=0))],
    }, index=pd.Index(["bending (270 deg vs previous rest)", "inflation"], name="response"))
    save_table(summary, "twenty_cycles", decimals=2)
    print(f"rest drift from cycle 1 to 20: {rest_drift[-1]:+.0f} equivalent deg")
    print(f"change within each 10 s rest: median {np.median(settling):+.0f} deg "
          f"(from {settling.min():+.0f} to {settling.max():+.0f})")

    fig, axes = plt.subplots(1, 2, figsize=(12, 3.9), constrained_layout=True)
    axes[0].plot(range(2, 21), bend_amp, "-o", label="bending response (270 deg vs previous rest)")
    axes[0].plot(range(1, 21), infl_amp, "-s", color="grey", label="inflation response")
    axes[0].axhline(1, ls=":", color="grey")
    axes[0].set(xlabel="Cycle", ylabel="Response amplitude (1 = mean)", title="Same movement, 20 times")
    axes[1].plot(range(1, 21), rest_drift, "-o", color="tab:red", label="rest, relative to cycle 1")
    axes[1].plot(range(1, 21), settling, "s", color="grey", label="change during each 10 s rest")
    axes[1].axhline(0, color="grey", lw=0.8)
    axes[1].set(xlabel="Cycle", ylabel="Along the bending pattern (equivalent deg)", title="The rest state moves")
    for ax in axes:
        ax.set_xticks([1, 5, 10, 15, 20])
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    save_figure(fig, "twenty_cycles")


def main():
    data = load_static_data()
    useful = data["useful"]
    recs, plateaus = load_all(useful)
    names = [channel_name(j, useful) for j in range(useful.sum())]
    clean, drifting = names.index("I9-M12"), names.index("I6-M9")

    overview(recs, plateaus)
    side_matching(data, recs, plateaus)
    drift(recs, plateaus, clean, drifting, useful)
    corrected = {k: correct_drift(recs[k], plateaus[k]) for k in helpers.hysteresis_recordings}
    drift_correction(recs, plateaus, corrected, drifting, useful)
    _, summaries = hysteresis(corrected, clean, useful)
    cycle_repeatability(corrected, summaries)
    twenty_cycles(recs, plateaus)


if __name__ == "__main__":
    main()
