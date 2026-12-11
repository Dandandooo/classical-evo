"""Rebuilds the lexicase figure used in the report from results/round3_per_run.csv: GSM8K test accuracy of every
selection rule in round 3, one dot per seed, a bar at the mean, the untrained model dashed.
Writes a PDF (for the report) and a PNG (for the README).

    python experiments/lexicase/scripts/make_figures.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES, FIG = os.path.join(HERE, "..", "results"), os.path.join(HERE, "..", "figures")
ORDER = [("mean (EGGROLL)", "Mean fitness (EGGROLL)"), ("mean, graded reward", "Mean fitness, graded reward"),
         ("lexicase", "Lexicase"), ("mini-batch lexicase B=2", "Mini-batch, $B=2$"),
         ("mini-batch lexicase B=4", "Mini-batch, $B=4$"), ("mini-batch lexicase B=8", "Mini-batch, $B=8$"),
         ("ε-lexicase ε=auto", "$\\varepsilon$-lexicase, $\\varepsilon$ = MAD"),
         ("ε-lexicase ε=0.05", "$\\varepsilon$-lexicase, $\\varepsilon=0.05$"),
         ("ε-lexicase ε=0.2", "$\\varepsilon$-lexicase, $\\varepsilon=0.2$"),
         ("ε-lexicase ε=0.75", "$\\varepsilon$-lexicase, $\\varepsilon=0.75$"),
         ("ε-lexicase, annealed ε", "$\\varepsilon$-lexicase, annealed"), ("shuffle control", "Shuffled fitness (control)")]
CONTROLS = {"mean (EGGROLL)", "mean, graded reward", "shuffle control"}


def main():
    runs = pd.read_csv(os.path.join(RES, "round3_per_run.csv"))
    base = pd.read_csv(os.path.join(RES, "round3_base_model_token_budget.csv"))
    base_test = float(base[(base.split == "test") & (base.tokens == 512)].accuracy.iloc[0])
    plt.rcParams.update({"font.family": "serif", "font.size": 8, "mathtext.fontset": "stix",
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(2.2, 2.55))
    rng = np.random.default_rng(0)
    for k, (key, lab) in enumerate(ORDER):
        y = len(ORDER) - 1 - k
        v = 100 * runs.loc[runs.method == key, "test_acc"].values
        col = "#555555" if key in CONTROLS else "#2B6CB0"
        ax.scatter(v, np.full(len(v), y) + rng.uniform(-0.12, 0.12, len(v)), s=8, color=col, alpha=0.55, lw=0, zorder=3)
        ax.plot([v.mean()] * 2, [y - 0.32, y + 0.32], color=col, lw=1.8, zorder=4, solid_capstyle="butt")
    ax.axvline(100 * base_test, color="#555555", ls="--", lw=0.9, zorder=1)
    ax.text(100 * base_test + 0.12, -0.4, "untrained", color="#555555", fontsize=7, va="bottom")
    for yy in (len(ORDER) - 2.5, len(ORDER) - 3.5, len(ORDER) - 6.5, 0.5):
        ax.axhline(yy, color="#DDDDDD", lw=0.6, zorder=0)
    ax.set_yticks(range(len(ORDER)))
    ax.set_yticklabels([lab for _, lab in ORDER][::-1])
    ax.tick_params(axis="y", length=0)
    ax.set(ylim=(-0.6, len(ORDER) - 0.4), xlim=(49.8, 56.2), xticks=[50, 52, 54, 56], xlabel="GSM8K test accuracy (%)")
    ax.set_title("No selection rule beats mean\nfitness or the untrained model", loc="left", fontsize=8)
    os.makedirs(FIG, exist_ok=True)
    for ext in ("pdf", "png"):
        out = os.path.join(FIG, f"lexicase_test_accuracy.{ext}")
        fig.savefig(out, bbox_inches="tight", dpi=200)
        print(out)
    plt.close(fig)


if __name__ == "__main__":
    main()
