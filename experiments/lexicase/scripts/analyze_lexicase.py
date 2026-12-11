"""Tables and a plot from a lexicase results folder (no GPU or model needed).

    python experiments/lexicase/scripts/analyze_lexicase.py --run-dir classical-evo-results/Qwen3.5-0.8B/lexicase

Writes into the run folder:
    runs.csv               one row per run (accuracy, convergence, selection diagnostics, drift)
    lexicase_summary.csv   per method: test accuracy over seeds, paired test against mean fitness, diagnostics
    truncation.csv         test gain split into questions the base model finished vs. was cut off on
    test_accuracy.png      one dot per seed, bar at the mean, untrained model dashed
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from egglab.analysis import runs_frame, truncation_correlation, truncation_frame  # noqa: E402
from egglab.lexicase import lexicase_summary, plot_test_accuracy  # noqa: E402
from egglab.trainer import load_results  # noqa: E402
from egglab.utils import unbits  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--rank", type=int, default=4, help="rank of the study runs")
    args = p.parse_args()
    f4 = lambda v: f"{v:.4g}"
    results = load_results(os.path.join(args.run_dir, "runs.jsonl"))
    if not results:
        sys.exit(f"no runs in {args.run_dir}/runs.jsonl")
    df = runs_frame(results)
    df.to_csv(os.path.join(args.run_dir, "runs.csv"), index=False)
    summ = lexicase_summary(df, results, args.rank)
    summ.to_csv(os.path.join(args.run_dir, "lexicase_summary.csv"))
    print("== SELECTION METHODS (test at each run's best validation checkpoint; diff/p: paired against mean "
          "fitness on the same questions, pooled over common seeds, optimistic p)")
    print(summ.to_string(float_format=f4))
    r0 = next(iter(results.values()))
    tokens, n_test = int(r0["cfg"]["max_new_tokens"]), len(unbits(r0["test_correct"]))
    base_path = os.path.join(args.run_dir, "base_evals.json")
    key = f"test{n_test}@{tokens}"
    if os.path.exists(base_path) and key in json.load(open(base_path)):
        b = json.load(open(base_path))[key]
        dt = truncation_frame({n: r for n, r in results.items() if r["cfg"]["rank"] == args.rank},
                              unbits(b["correct"]), unbits(b["finished"]))
        dt.to_csv(os.path.join(args.run_dir, "truncation.csv"), index=False)
        print(f"\n== TRUNCATION: correlation between test gain and fewer cut-off answers across {len(dt)} runs: "
              f"{truncation_correlation(dt):.2f}")
        print(dt.groupby("method")[["test_gain", "cut_off_drop", "gain_where_base_finished",
                                    "gain_where_base_cut_off"]].mean().to_string(float_format=f4))
    plot_test_accuracy(df[df["rank"] == args.rank], r0["test_base"], os.path.join(args.run_dir, "test_accuracy.png"))
    print(f"\nplot: {os.path.join(args.run_dir, 'test_accuracy.png')}")


if __name__ == "__main__":
    main()
