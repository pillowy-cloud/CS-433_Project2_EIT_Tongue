"""Train and save the final model (Ridge on 2-6 cm, the same for both directions) and plot its coefficients."""

import joblib
import matplotlib.pyplot as plt
import numpy as np

import helpers
from evaluation import fit_with_grid
from helpers import channel_name, grid_map, load_static_data, save_figure, select_for_models
from models import ridge_model


def main():
    data = load_static_data()
    useful = data["useful"]
    helpers.models_dir.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for ax, d in zip(axes, helpers.static_folders):
        x, y, meta = select_for_models(data, d)
        model, params = fit_with_grid(*ridge_model(), x, y, meta.level_cm.values)
        path = helpers.models_dir / f"bending_{d}_ridge.joblib"
        joblib.dump(model, path)
        coef = model.named_steps["ridge"].coef_
        top = np.argsort(-np.abs(coef))[:6]
        print(f"{helpers.direction_names[d]}: alpha = {params['ridge__alpha']:.1f}, saved to {path.name}")
        print("   largest coefficients: " + ", ".join(f"{channel_name(j, useful)} ({coef[j]:+.3f})" for j in top))

        im = grid_map(ax, coef, useful, vmax=np.abs(coef).max(), show_ylabel=(d == "up"))
        ax.set_title(f"{helpers.direction_names[d]}: Ridge coefficients")
        fig.colorbar(im, ax=ax, shrink=0.8, label="cm per std of channel")
    save_figure(fig, "ridge_coefficients")

    model = joblib.load(helpers.models_dir / "bending_down_ridge.joblib")
    x, y, _ = select_for_models(data, "down")
    print("reload check, first predictions (cm):", np.round(model.predict(x[:5]), 2), "true:", y[:5])


if __name__ == "__main__":
    main()
