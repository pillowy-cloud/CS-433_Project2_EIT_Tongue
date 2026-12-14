"""Learning curve: how many training frames per gesture are needed (calibration time of the classifier)."""

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import accuracy_score

import helpers
from helpers import load_best_params, load_data, save_figure, save_table
from models import with_params

# Shown models: the final model, the best non-linear model, the course baseline and the most flexible model.
shown = ["LDA", "Random Forest", "RBF SVM", "Logistic regression"]
# Starts at 2 frames: LDA needs more training frames than classes (8).
n_frames = [2, 3, 5, 10, 20, 40]
test_start = 60


def learning_curve(data, params):
    """Train on the first n frames of every recording, test on frames 60-99 of every recording."""
    x, y, frame = data["x"], data["y"], data["ds"].frame_idx
    test = frame >= test_start
    rows = []
    for n in n_frames:
        train = frame < n
        for name in shown:
            model = with_params(name, params[name], helpers.seed)
            acc = accuracy_score(y[test], model.fit(x[train], y[train]).predict(x[test]))
            rows.append({"model": name, "frames_per_gesture": n, "accuracy": acc})
    table = pd.DataFrame(rows).pivot(index="frames_per_gesture", columns="model", values="accuracy")[shown]
    save_table(table, "learning_curve")

    fig, ax = plt.subplots(figsize=(6.5, 4), constrained_layout=True)
    for name in shown:
        ax.plot(n_frames, table[name], "-o", label=name)
    ax.set_xscale("log")
    ax.set_xticks(n_frames, [str(n) for n in n_frames])
    ax.minorticks_off()
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("training frames per gesture (first frames of each recording)")
    ax.set_ylabel(f"accuracy on frames {test_start}-99")
    ax.set_title("Learning curve")
    ax.grid(alpha=0.3)
    ax.legend()
    save_figure(fig, "learning_curve")


if __name__ == "__main__":
    learning_curve(load_data(), load_best_params())
