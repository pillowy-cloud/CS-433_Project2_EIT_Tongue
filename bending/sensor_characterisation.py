"""Bending as a sensor: detection limit, linear range, sensitivity, resolution and repeatability.

This script uses all levels (0-6 cm) on purpose: the detection limit it finds (2 cm) is the reason
why the models of the other scripts only use 2-6 cm.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

import helpers
from evaluation import block_means, fit_with_grid, line_fit, predict_leave_one_group_out
from helpers import colors, load_static_data, save_figure, save_table, select
from models import ridge_model

names = helpers.direction_names


def detection_limit(data, honest):
    """Smallest level whose mean response stays above rest mean + 3 std (single frames and 10-frame means)."""
    rows, thresholds = [], {}
    for d in helpers.static_folders:
        _, y, _ = select(data, d)
        p = honest[d]
        for k in (1, 10):
            rest = block_means(p[y == 0], k)
            threshold = rest.mean() + 3 * rest.std()
            thresholds[(d, k)] = threshold
            level_means = {v: block_means(p[y == v], k).mean() for v in range(1, 7)}
            detected = [v for v in range(1, 7) if all(level_means[u] > threshold for u in range(v, 7))]
            rows.append({"direction": names[d], "frames_averaged": k, "rest_mean": rest.mean(), "rest_std": rest.std(),
                         "threshold": threshold, "detection_limit_cm": min(detected) if detected else np.nan})

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True, constrained_layout=True)
    for ax, d in zip(axes, helpers.static_folders):
        _, y, _ = select(data, d)
        ax.boxplot([block_means(honest[d][y == v], 10) for v in range(7)], positions=range(7))
        ax.axhline(thresholds[(d, 10)], ls="--", color="grey", label="threshold (10-frame means)")
        ax.set(xlabel="True tendon displacement (cm)", ylabel="Predicted displacement, 10-frame means (cm)",
               title=names[d])
        ax.grid(alpha=0.3)
        ax.legend(loc="upper left")
    save_figure(fig, "detection_limit")
    return pd.DataFrame(rows)


def linearity(data, honest):
    """Slope, R2 and largest deviation of a line fitted on 2-6 cm, for the raw signal and the model output."""
    rows = []
    levels = np.arange(7.0)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), constrained_layout=True)
    for d in helpers.static_folders:
        x, y, _ = select(data, d)
        rms = 1e4 * np.array([np.sqrt((x[y == v].mean(axis=0) ** 2).mean()) for v in levels])
        output = np.array([honest[d][y == v].mean() for v in levels])
        for signal_name, signal, ax in [("raw RMS (1e-4 units)", rms, axes[0]), ("model output (cm)", output, axes[1])]:
            for fit_range, sel in [("2-6 cm", levels >= 2), ("0-6 cm", levels >= 0)]:
                a, b, r2, dev = line_fit(levels[sel], signal[sel])
                span = signal[levels >= 2].max() - signal[levels >= 2].min()
                rows.append({"direction": names[d], "signal": signal_name, "fit_range": fit_range,
                             "slope": a, "r2": r2, "max_deviation_pct_span": 100 * dev / span})
            a, b, _, _ = line_fit(levels[levels >= 2], signal[levels >= 2])
            ax.plot(levels, signal, "o", color=colors[d], label=names[d])
            ax.plot([0, 6.3], [b, a * 6.3 + b], "-", color=colors[d], alpha=0.6)
    axes[0].set(xlabel="Tendon displacement (cm)", ylabel="RMS of mean dV map (x1e-4)", title="Raw sensor signal")
    axes[1].set(xlabel="Tendon displacement (cm)", ylabel="Mean predicted displacement (cm)", title="Model output")
    axes[1].plot([0, 6], [0, 6], "k:", lw=1)
    for ax in axes:
        ax.axvspan(-0.3, 2, color="grey", alpha=0.15)
        ax.grid(alpha=0.3)
        ax.legend(loc="upper left")
    save_figure(fig, "linearity_and_sensitivity")
    return pd.DataFrame(rows)


def resolution(data, honest):
    """Std of the prediction at a fixed level (2-6 cm) for single frames and k-frame means, with the 1/sqrt(k) law."""
    ks = [1, 2, 5, 10, 20]
    table = {}
    fig, ax = plt.subplots(figsize=(6, 4))
    for d in helpers.static_folders:
        _, y, _ = select(data, d)
        res = [np.mean([block_means(honest[d][y == v], k).std() for v in range(2, 7)]) for k in ks]
        table[names[d]] = res
        ax.plot(ks, res, "-o", color=colors[d], label=f"{names[d]} (measured)")
        ax.plot(ks, res[0] / np.sqrt(ks), ":", color=colors[d], label=f"{names[d]} (1/sqrt(k))")
    ax.set_xscale("log")
    ax.set_xticks(ks, ks)
    ax.set(xlabel="Frames averaged (k)", ylabel="Std of prediction (cm)", title="Resolution vs averaging",
           ylim=(0, None))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    save_figure(fig, "resolution")
    return pd.DataFrame(table, index=pd.Index(ks, name="frames_averaged"))


def repeatability(data, honest):
    """Compare the extra rest file (00) with the 0 cm file and measure the drift of the prediction inside each file."""
    file_id = (data["meta"].direction + "/" + data["meta"].file).values
    noise = pd.DataFrame(data["delta"]).groupby(file_id).std().mean().values
    noise_distance = np.sqrt((noise ** 2).sum() * 2 / 100)
    rows = []
    for d in helpers.static_folders:
        x, y, meta = select(data, d)
        x00, _, _ = select(data, d, file_00=True)
        model, params = fit_with_grid(*ridge_model(), x, y, meta.level_cm.values)
        drifts = []
        for v in range(7):
            p = honest[d][y == v]
            drifts.append(np.polyfit(np.arange(len(p)), p, 1)[0] * (len(p) - 1))
        p0, p00 = model.predict(x[y == 0]).mean(), model.predict(x00).mean()
        rows.append({"direction": names[d],
                     "dist_00_to_0": np.linalg.norm(x00.mean(axis=0) - x[y == 0].mean(axis=0)),
                     "dist_0_to_1": np.linalg.norm(x[y == 1].mean(axis=0) - x[y == 0].mean(axis=0)),
                     "dist_from_noise_only": noise_distance,
                     "alpha": params["ridge__alpha"], "pred_file_0": p0, "pred_file_00": p00,
                     "difference_00_minus_0": p00 - p0, "mean_abs_drift_in_file": np.mean(np.abs(drifts)),
                     "max_abs_drift_in_file": np.max(np.abs(drifts))})
    return pd.DataFrame(rows).set_index("direction")


def main():
    data = load_static_data()
    honest = {}
    for d in helpers.static_folders:
        x, y, meta = select(data, d)
        honest[d] = predict_leave_one_group_out(*ridge_model(), x, y, meta.level_cm.values)
        print(f"{names[d]}: Ridge leave-one-level-out MAE on 0-6 cm = {mean_absolute_error(y, honest[d]):.3f} cm")

    lod = detection_limit(data, honest)
    lin = linearity(data, honest)
    res = resolution(data, honest)
    rep = repeatability(data, honest)
    save_table(lod.set_index(["direction", "frames_averaged"]), "detection_limit")
    save_table(lin.set_index(["direction", "signal", "fit_range"]), "linearity")
    save_table(res, "resolution")
    save_table(rep, "repeatability_static")

    sheet = {}
    for d in helpers.static_folders:
        n = names[d]
        out = lin[(lin.direction == n) & (lin.signal == "model output (cm)") & (lin.fit_range == "2-6 cm")].iloc[0]
        raw = lin[(lin.direction == n) & (lin.signal == "raw RMS (1e-4 units)") & (lin.fit_range == "2-6 cm")].iloc[0]
        single = lod[(lod.direction == n) & (lod.frames_averaged == 1)].iloc[0]
        averaged = lod[(lod.direction == n) & (lod.frames_averaged == 10)].iloc[0]
        sheet[n] = {
            "detection limit, single frame (cm)": single.detection_limit_cm,
            "detection limit, 10-frame mean (cm)": averaged.detection_limit_cm,
            "raw sensitivity on 2-6 cm (1e-4 per cm)": round(raw.slope, 3),
            "output linearity R2 (2-6 cm)": round(out.r2, 3),
            "max non-linearity (% of span)": round(out.max_deviation_pct_span, 1),
            "resolution, single frame (cm)": round(res.loc[1, n], 3),
            "resolution, 10-frame mean (cm)": round(res.loc[10, n], 3),
            "repeatability at rest, 00 - 0 (cm)": round(rep.loc[n, "difference_00_minus_0"], 3),
            "mean drift within a file (cm)": round(rep.loc[n, "mean_abs_drift_in_file"], 3),
        }
    save_table(pd.DataFrame(sheet), "sensor_datasheet")


if __name__ == "__main__":
    main()
