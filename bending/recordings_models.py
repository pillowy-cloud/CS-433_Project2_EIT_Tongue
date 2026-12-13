"""Predict the motor angle on the continuous recordings: Ridge vs non-linear models, with and without branch memory.

Each cycle is left out in turn. "One per branch" means one model trained on the increasing-angle
plateaus and another on the decreasing-angle plateaus; the branch is known from the motor command.
Run recordings_analysis.py first for the summary table at the end.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

import helpers
from evaluation import fit_with_grid, predict_leave_one_group_out
from helpers import branch_colors, branch_names, load_static_data, save_figure, save_table
from models import recording_models, ridge_model
from recordings import correct_drift, find_plateaus, read_recording


rec_names = helpers.recording_names


def evaluate(corrected):
    """Leave-one-cycle-out MAE (deg) of every model on every recording."""
    models = recording_models()
    rows, bias_rows, preds = [], [], {}
    for k, (x, info) in corrected.items():
        y, cycles, branch = info.angle.values, info.cycle.values, info.branch.values
        row = {"recording": rec_names[k], "frames": len(y)}
        for name, (model, grid) in models.items():
            preds[(k, name)] = predict_leave_one_group_out(model, grid, x, y, cycles)
            row[name] = mean_absolute_error(y, preds[(k, name)])
        for name in ["Ridge", "ExtraTrees"]:
            model, grid = models[name]
            p = np.empty(len(y))
            for b in (1, -1):
                sel = branch == b
                p[sel] = predict_leave_one_group_out(model, grid, x[sel], y[sel], cycles[sel])
            preds[(k, f"{name}, one per branch")] = p
            row[f"{name}, one per branch"] = mean_absolute_error(y, p)
        rows.append(row)
        for name in ["Ridge", "Ridge, one per branch", "ExtraTrees, one per branch"]:
            e = preds[(k, name)] - y
            bias_rows.append({"recording": rec_names[k], "model": name,
                              "mean_error_increasing": e[branch == 1].mean(),
                              "mean_error_decreasing": e[branch == -1].mean()})
        print(f"{rec_names[k]} done")
    table = pd.DataFrame(rows).set_index("recording")
    save_table(table, "recording_models_mae_deg", decimals=1)
    save_table((100 * table.drop(columns="frames") / helpers.full_scale_deg), "recording_models_mae_pct", decimals=1)
    save_table(pd.DataFrame(bias_rows).set_index(["recording", "model"]), "recording_models_bias", decimals=1)
    return table, preds

def cross_recording(corrected):
    """Train Ridge on one recording and test it on another one, with one model or one model per branch."""
    rows = []
    for k_train, (x_train, info_train) in corrected.items():
        for k_test, (x_test, info_test) in corrected.items():
            if k_train == k_test:
                continue
            y_train, y_test = info_train.angle.values, info_test.angle.values
            cycles = info_train.cycle.values
            single, _ = fit_with_grid(*ridge_model(), x_train, y_train, cycles)
            p = np.empty(len(y_test))
            for b in (1, -1):
                tr, te = info_train.branch.values == b, info_test.branch.values == b
                model, _ = fit_with_grid(*ridge_model(), x_train[tr], y_train[tr], cycles[tr])
                p[te] = model.predict(x_test[te])
            rows.append({"train": rec_names[k_train], "test": rec_names[k_test],
                         "Ridge": mean_absolute_error(y_test, single.predict(x_test)),
                         "Ridge, one per branch": mean_absolute_error(y_test, p)})
    table = pd.DataFrame(rows).set_index(["train", "test"])
    save_table(table, "cross_recording_mae_deg", decimals=1)
    print("mean over the six pairs:", table.mean().round(1).to_dict())


def plot_predictions(corrected, table, preds, k="45a"):
    """Predicted vs measured angle without and with branch memory."""
    _, info = corrected[k]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=True, constrained_layout=True)
    for ax, name in zip(axes, ["Ridge", "Ridge, one per branch", "ExtraTrees, one per branch"]):
        p = preds[(k, name)]
        for b in (1, -1):
            sel = info.branch.values == b
            ax.scatter(info.angle.values[sel], p[sel], s=3, alpha=0.3, color=branch_colors[b], label=branch_names[b])
        ax.plot([-280, 280], [-280, 280], "k--", lw=1, label="ideal")
        ax.set(xlabel="Measured motor angle (deg)", title=f"{name}: MAE {table.loc[rec_names[k], name]:.1f} deg")
        ax.grid(alpha=0.3)
        ax.legend(loc="upper left", fontsize=8, markerscale=4)
    axes[0].set_ylabel("Predicted angle (deg)")
    save_figure(fig, "recording_models")


def summary(table):
    """One table with the main numbers of the continuous recordings."""
    try:
        drift = pd.read_csv(helpers.tables_dir / "drift.csv", index_col=0)
        hyst = pd.read_csv(helpers.tables_dir / "hysteresis.csv", index_col=0)
        rep = pd.read_csv(helpers.tables_dir / "cycle_repeatability.csv", index_col=0)
    except FileNotFoundError:
        print("run recordings_analysis.py first to get the summary table")
        return
    sheet = {}
    for k in helpers.hysteresis_recordings:
        n = rec_names[k]
        sheet[n] = {
            "rest drift at the end / response": drift.loc[n, "drift_over_response"],
            "hysteresis, largest gap (deg)": hyst.loc[n, "largest_gap_deg"],
            "hysteresis, largest gap (% of 540 deg)": hyst.loc[n, "hysteresis_pct_540"],
            "hysteresis, mean gap (deg)": hyst.loc[n, "mean_abs_gap_deg"],
            "R2 within branch, increasing": hyst.loc[n, "r2_increasing"],
            "R2 within branch, decreasing": hyst.loc[n, "r2_decreasing"],
            "amplitude CV at +270 deg (%)": rep.loc[n, "amplitude_cv_pct_+270"],
            "amplitude CV at -270 deg (%)": rep.loc[n, "amplitude_cv_pct_-270"],
            "spread between cycles (% of 540 deg)": rep.loc[n, "spread_pct_540"],
            "MAE Ridge (deg)": table.loc[n, "Ridge"],
            "MAE best non-linear, no memory (deg)": table.loc[n, ["SVR (RBF)", "ExtraTrees"]].min(),
            "MAE Ridge one per branch (deg)": table.loc[n, "Ridge, one per branch"],
            "MAE ExtraTrees one per branch (deg)": table.loc[n, "ExtraTrees, one per branch"],
        }
    save_table(pd.DataFrame(sheet), "recordings_datasheet", decimals=2)


def main():
    useful = load_static_data()["useful"]
    corrected = {}
    for k, folder in helpers.hysteresis_recordings.items():
        rec = read_recording(helpers.hysteresis_dir / folder, useful)
        corrected[k] = correct_drift(rec, find_plateaus(rec))
    table, preds = evaluate(corrected)
    plot_predictions(corrected, table, preds)
    cross_recording(corrected)
    summary(table)


if __name__ == "__main__":
    main()
