"""The untrained model at several answer budgets: how many answers are cut off, and how accurate the finished and
the cut-off answers are. At 256 tokens three quarters of Qwen3.5-0.8B's answers were cut off.

    python experiments/hyperparameter_survey/scripts/token_budget.py
    python experiments/hyperparameter_survey/scripts/token_budget.py --budgets val:256 val:512 val:1024 test:512
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from egglab.cli import add_common_args, build_context  # noqa: E402
from egglab.survey import token_budget_frame  # noqa: E402


def main():
    p = add_common_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    p.add_argument("--budgets", nargs="+", default=["val:256", "val:512", "val:1024", "test:512"],
                   help="split:tokens pairs")
    args = p.parse_args()
    budgets = [(b.split(":")[0], int(b.split(":")[1])) for b in args.budgets]
    if args.dry_run:
        budgets = [(s, max(4, t // 64)) for s, t in budgets]
    ctx, run_dir = build_context(args, "survey")
    df = token_budget_frame(ctx, budgets)
    df.to_csv(os.path.join(run_dir, "token_budget.csv"), index=False)
    print(df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
