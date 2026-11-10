"""Paired comparison of train rewards against a baseline run. Runs with the same seed and prompts_per_step see the
same prompts each step, so per-step differences cancel prompt difficulty, which dominates the raw curves.

    python scripts/paired_diff.py runs/sweep_base runs/sweep_*
"""
import argparse
import json
from pathlib import Path


def train_rewards(run_dir):
    lines = (Path(run_dir) / "metrics.jsonl").read_text().splitlines()
    return {m["step"]: m["train_reward"] for m in map(json.loads, lines) if "train_reward" in m}


def stats(xs):
    n = len(xs)
    mean = sum(xs) / n
    se = (sum((x - mean) ** 2 for x in xs) / (n - 1) / n) ** 0.5 if n > 1 else float("nan")
    return mean, se


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("baseline")
    p.add_argument("runs", nargs="+")
    args = p.parse_args()
    base = train_rewards(args.baseline)
    print(f"{'run':<28}{'steps':>6}{'diff':>9}{'se':>8}{'2nd half':>10}{'se':>8}")
    for run in args.runs:
        if Path(run) == Path(args.baseline):
            continue
        r = train_rewards(run)
        diffs = [r[s] - base[s] for s in sorted(r.keys() & base.keys())]
        if len(diffs) < 2:
            continue
        m, se = stats(diffs)
        m2, se2 = stats(diffs[len(diffs) // 2:])
        print(f"{Path(run).name:<28}{len(diffs):>6}{m:>+9.4f}{se:>8.4f}{m2:>+10.4f}{se2:>8.4f}")


if __name__ == "__main__":
    main()
