"""What does the reward look like to lexicase? Scores one untrained EGGROLL population on fixed training problems
(no training) and reports how often the 0/1 and the graded reward separate members, how many members lexicase
would select at each epsilon, and a suggested epsilon for the graded reward.

    python experiments/lexicase/scripts/reward_diagnostics.py                       # 16 members x 64 problems, 512 tokens
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

import numpy as np  # noqa: E402

from egglab.cli import add_common_args, build_context, reward_context  # noqa: E402
from egglab.lexicase import EPS_GRID, STUDY_ES, epsilon_table, population_rewards, reward_stats  # noqa: E402


def main():
    p = add_common_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    p.add_argument("--n-prompts", type=int, default=64)
    p.add_argument("--population", type=int, default=STUDY_ES["population"])
    p.add_argument("--sigma", type=float, default=STUDY_ES["sigma"])
    p.add_argument("--rank", type=int, default=STUDY_ES["rank"])
    p.add_argument("--max-new-tokens", type=int, default=STUDY_ES["max_new_tokens"])
    p.add_argument("--cases-per-step", type=int, default=STUDY_ES["prompts_per_step"],
                   help="size of the random problem subsets lexicase is run on (as in one ES step)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    if args.dry_run:
        args.n_prompts, args.population, args.sigma, args.max_new_tokens, args.cases_per_step = 16, 8, 0.3, 10, 8
    ctx, run_dir = build_context(args, "lexicase")
    rng = np.random.default_rng(args.seed)
    items = [ctx.train[k] for k in rng.choice(len(ctx.train), args.n_prompts, replace=False)]
    with reward_context(args):
        RD = population_rewards(ctx, items, args.population, args.sigma, args.rank, args.max_new_tokens, args.seed)
    with open(os.path.join(run_dir, "reward_diagnostics_raw.json"), "w") as f:
        json.dump(RD, f)
    table, eps_best = epsilon_table(RD, EPS_GRID, args.cases_per_step)
    stats = reward_stats(RD, eps_best)
    table.to_csv(os.path.join(run_dir, "epsilon_table.csv"), index=False)
    with open(os.path.join(run_dir, "reward_diagnostics.json"), "w") as f:
        json.dump(stats, f, indent=1)
    print(json.dumps({k: round(v, 4) for k, v in stats.items()}, indent=1))
    print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"suggested epsilon for the graded reward: {eps_best:g}")


if __name__ == "__main__":
    main()
