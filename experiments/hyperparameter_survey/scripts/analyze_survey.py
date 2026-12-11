"""Tables and plots from a survey results folder (no GPU or model needed).

    python experiments/hyperparameter_survey/scripts/analyze_survey.py --run-dir classical-evo-results/Qwen3.5-0.8B/survey

Writes into the run folder:
    runs.csv              one row per run (accuracy, convergence, drift, diagnostics)
    rank_summary.csv      per rank: test accuracy over seeds, paired test against rank 4, convergence, cost
    step_size_check.csv   measured step and drift against lr/sqrt(N) and lr*sqrt(T/N)
    truncation.csv        test gain split into questions the base model finished vs. was cut off on
    rank_survey.png       accuracy, learning curves, steps to +5/+10 points, cost per step
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

import numpy as np  # noqa: E402

from egglab.analysis import runs_frame, truncation_correlation, truncation_frame  # noqa: E402
from egglab.survey import bench_frame, plot_rank_survey, rank_summary, step_size_frame  # noqa: E402
from egglab.trainer import load_results  # noqa: E402
from egglab.utils import unbits  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--r0", type=int, default=4, help="reference rank for the paired comparisons")
    args = p.parse_args()
    f4 = lambda v: f"{v:.4g}"
    results = load_results(os.path.join(args.run_dir, "runs.jsonl"))
    if not results:
        sys.exit(f"no runs in {args.run_dir}/runs.jsonl")
    df = runs_frame(results)
    df.to_csv(os.path.join(args.run_dir, "runs.csv"), index=False)
    tokens = int(next(iter(results.values()))["cfg"]["max_new_tokens"])

    bench = None
    bpath = os.path.join(args.run_dir, "rank_benchmark.json")
    if os.path.exists(bpath):
        bench = bench_frame(json.load(open(bpath))["rows"], tokens)
    summ = rank_summary(df, results, bench, args.r0)
    summ.to_csv(os.path.join(args.run_dir, "rank_summary.csv"))
    print("== RANK SURVEY (mean fitness; test at each run's best validation checkpoint)")
    print(summ.to_string(float_format=f4))

    sc = step_size_frame(results)
    if len(sc):
        sc.to_csv(os.path.join(args.run_dir, "step_size_check.csv"), index=False)
        print(f"\n== STEP SIZE: measured / (lr/sqrt(N)) = {sc.step_ratio.min():.3f} to {sc.step_ratio.max():.3f}; "
              f"drift / (step*sqrt(T)) = {sc.walk_ratio.min():.3f} to {sc.walk_ratio.max():.3f} "
              f"(1 = random walk); drift {sc.drift_final.min():.2e} to {sc.drift_final.max():.2e}")

    base_path = os.path.join(args.run_dir, "base_evals.json")
    n_test = len(unbits(next(iter(results.values()))["test_correct"]))
    key = f"test{n_test}@{tokens}"
    if os.path.exists(base_path) and key in json.load(open(base_path)):
        b = json.load(open(base_path))[key]
        dt = truncation_frame(results, unbits(b["correct"]), unbits(b["finished"]),
                              group_of=lambda r: f"{r['label']}, rank {r['cfg']['rank']}")
        dt.to_csv(os.path.join(args.run_dir, "truncation.csv"), index=False)
        print(f"\n== TRUNCATION: correlation between test gain and fewer cut-off answers across {len(dt)} runs: "
              f"{truncation_correlation(dt):.2f}")
        print(dt.groupby("method")[["test_gain", "cut_off_drop", "gain_where_base_finished",
                                    "gain_where_base_cut_off"]].mean().to_string(float_format=f4))
    if not np.isnan(summ.test_acc).all():
        plot_rank_survey(df, results, summ, os.path.join(args.run_dir, "rank_survey.png"))
        print(f"\nplot: {os.path.join(args.run_dir, 'rank_survey.png')}")


if __name__ == "__main__":
    main()
