"""Rebuilds the survey figure used in the report from the result files committed in ../results:
change in validation accuracy at the last step against drift, for round-1 runs (drift predicted as
lr*sqrt(T/N), because round 1 did not log it) and round-2 runs with a constant learning rate (drift measured).
Writes a PDF (for the report) and a PNG (for the README).

    python experiments/hyperparameter_survey/scripts/make_figures.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES, FIG = os.path.join(HERE, "..", "results"), os.path.join(HERE, "..", "figures")


def main():
    r1 = pd.read_csv(os.path.join(RES, "round1_one_factor_survey.csv"))
    r1b = pd.read_csv(os.path.join(RES, "round1_selection_runs.csv"))
    r2 = pd.read_csv(os.path.join(RES, "round2_one_factor_survey.csv"))
    r2b = pd.read_csv(os.path.join(RES, "round2_selection_runs.csv"))
    r2 = r2[r2.lr_schedule == "constant"]
    x_p = np.r_[r1.lr * np.sqrt(r1.steps / r1.population), r1b.lr * np.sqrt(r1b.steps / r1b.population)]
    y_p = 100 * np.r_[r1.val_final - r1.val_base, r1b.val_final - r1b.val_base]
    x_m = np.r_[r2.drift_final, r2b.drift_final]
    y_m = 100 * np.r_[r2.val_final - r2.val_base, r2b.val_final - r2b.val_base]
    probe = pd.DataFrame(json.load(open(os.path.join(RES, "round2_probe.json"))))
    breaks = probe.loc[probe.pop_acc < 0.25 * probe.base_acc, "sigma"].min()

    plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(3.0, 2.3))
    ax.axvspan(0.95 * breaks, 5.5e-3, color="#EEEEEE", lw=0, zorder=0)
    ax.text(1.05 * breaks, 15, "one random mutation\nthis large breaks\nthe model", color="#555555", fontsize=7, va="center")
    ax.axhline(0, color="#555555", lw=0.8)
    ax.scatter(x_p, y_p, s=18, facecolors="none", edgecolors="#555555", lw=0.9, label="round 1 (drift predicted)", zorder=3)
    ax.scatter(x_m, y_m, s=16, color="#2B6CB0", alpha=0.8, lw=0, label="round 2 (drift measured)", zorder=4)
    ax.set_xscale("log")
    ticks = [2.5e-4, 5e-4, 1e-3, 2e-3, 4e-3]
    ax.set_xticks(ticks)
    ax.set_xticklabels(["0.25", "0.5", "1", "2", "4"])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set(xlim=(2e-4, 5.5e-3), ylim=(-30, 22), xlabel="Drift, RMS change per weight ($\\times10^{-3}$)",
           ylabel="Change in validation\naccuracy (points)")
    ax.set_title("Training collapses once the weights\ndrift near $2\\times10^{-3}$", loc="left", fontsize=8)
    ax.legend(loc="lower left", fontsize=7, frameon=False)
    os.makedirs(FIG, exist_ok=True)
    for ext in ("pdf", "png"):                      # PDF for the report, PNG for the README
        out = os.path.join(FIG, f"survey_noise_drift.{ext}")
        fig.savefig(out, bbox_inches="tight", dpi=200)
        print(out)
    plt.close(fig)


if __name__ == "__main__":
    main()
