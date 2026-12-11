"""How much damage does one random EGGROLL mutation do? Scores random mutations of the untrained model at several
noise scales on fixed training prompts, without any training (round 2 of the survey).

    python experiments/hyperparameter_survey/scripts/mutation_probe.py
    python experiments/hyperparameter_survey/scripts/mutation_probe.py --sigmas 5e-4 1e-3 2e-3 --rank 4 --max-new-tokens 512
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from egglab.cli import add_common_args, build_context, reward_context  # noqa: E402
from egglab.survey import PROBE_SIGMAS, mutation_probe  # noqa: E402


def main():
    p = add_common_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    p.add_argument("--sigmas", type=float, nargs="+", default=PROBE_SIGMAS)
    p.add_argument("--population", type=int, default=32)
    p.add_argument("--rank", type=int, default=1)
    p.add_argument("--n-prompts", type=int, default=16)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    if args.dry_run:
        args.sigmas, args.max_new_tokens, args.population = [0.05, 0.2, 0.8], 10, 8
    ctx, run_dir = build_context(args, "survey")
    rng = np.random.default_rng(args.seed)
    items = [ctx.train[k] for k in rng.choice(len(ctx.train), args.n_prompts, replace=False)]
    with reward_context(args):
        rows = mutation_probe(ctx, items, args.sigmas, args.population, args.rank, args.seed, args.max_new_tokens)
    with open(os.path.join(run_dir, "probe.json"), "w") as f:
        json.dump(rows, f, indent=1)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(run_dir, "probe.csv"), index=False)
    print(df.to_string(index=False, float_format=lambda v: f"{v:.4g}"))


if __name__ == "__main__":
    main()
