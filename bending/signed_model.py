"""One model with a signed target (down < 0 < up) against one model per direction, and what separates the directions."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

import helpers
from evaluation import predict_leave_one_group_out
from helpers import (change_from_rest, channel_name, colors, grid_map, load_static_data, save_figure, save_table,
                     select, select_for_models)
from models import ridge_model

names = helpers.direction_names


def signed_model(data):
    """Leave-one-signed-level-out with one Ridge for both directions (levels -6 to -2 and 2 to 6 cm)."""
    x_up, y_up, meta_up = select_for_models(data, "up")
    x_down, y_down, meta_down = select_for_models(data, "down")
    x = np.vstack([x_up, x_down])
    y = np.concatenate([y_up, -y_down])
    session = np.array(["up"] * len(y_up) + ["down"] * len(y_down))
    p = predict_leave_one_group_out(*ridge_model(), x, y, y)

    rows = []
    for d, sign, x_d, y_d, meta in [("up", 1, x_up, y_up, meta_up), ("down", -1, x_down, y_down, meta_down)]:
        separate = predict_leave_one_group_out(*ridge_model(), x_d, y_d, meta.level_cm.values)
        own = session == d
        rows.append({"direction": names[d],
                     "signed_model_mae": mean_absolute_error(y[own], p[own]),
                     "separate_model_mae": mean_absolute_error(y_d, separate),
                     "direction_correct_pct": 100 * np.mean(np.sign(p[own]) == sign)})
    save_table(pd.DataFrame(rows).set_index("direction"), "signed_model")

    rng = np.random.default_rng(helpers.seed)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot([-6.5, 6.5], [-6.5, 6.5], "k--", lw=1, label="ideal")
    for d in helpers.static_folders:
        own = session == d
        ax.scatter(y[own] + rng.uniform(-0.15, 0.15, own.sum()), p[own], s=4, alpha=0.3, color=colors[d])
        levels = np.unique(y[own])
        ax.plot(levels, [p[own & (y == v)].mean() for v in levels], "s", color=colors[d], label=names[d])
    ax.axhline(0, color="grey", lw=0.8)
    ax.set(xlabel="True signed displacement (cm), down < 0 < up", ylabel="Predicted signed displacement (cm)",
           title="One Ridge model for both directions")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left")
    save_figure(fig, "signed_model")


def direction_difference(data):
    """Compare the change at 5-6 cm (vs own 0 cm) of the two directions, in units of noise."""
    useful = data["useful"]
    file_id = (data["meta"].direction + data["meta"].file).values
    noise = pd.DataFrame(data["delta"]).groupby(file_id).std().mean().values
    change = {d: change_from_rest(data, d) for d in helpers.static_folders}
    diff = change["down"] - change["up"]
    rest = {}
    for d in helpers.static_folders:
        x, y, _ = select(data, d)
        rest[d] = x[y == 0].mean(axis=0)
    session = rest["down"] - rest["up"]
    sigma = noise * np.sqrt(2 / 200 + 2 / 100)
    z = diff / sigma
    rms = lambda v: np.sqrt((v ** 2).mean())
    print(f"\ncorrelation between the up and down changes: {np.corrcoef(change['up'], change['down'])[0, 1]:.2f}")
    print(f"RMS of the difference {rms(diff):.5f}, expected from noise {rms(sigma):.5f}, "
          f"session offset at 0 cm {rms(session):.5f}")
    for j in np.argsort(-np.abs(z))[:6]:
        print(f"   {channel_name(j, useful):7s} up {change['up'][j]:+.4f}  down {change['down'][j]:+.4f}  "
              f"difference {z[j]:+.0f} sigma")

    vmax = np.abs(np.concatenate([change["up"], change["down"], diff])).max()
    fig, axes = plt.subplots(1, 4, figsize=(16, 4), constrained_layout=True)
    panels = [("Change, bending up", change["up"]), ("Change, bending down", change["down"]),
              ("Difference (down - up)", diff), ("Session offset at 0 cm", session)]
    for ax, (title, values) in zip(axes, panels):
        im = grid_map(ax, values, useful, vmax=vmax, show_ylabel=(ax is axes[0]))
        ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=axes, shrink=0.8, label="change in mean dV")
    save_figure(fig, "direction_difference")


def main():
    data = load_static_data()
    signed_model(data)
    direction_difference(data)


if __name__ == "__main__":
    main()
