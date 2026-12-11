"""Round 2 of the survey: change one setting at a time around a base setting (noise scale, learning rate and
schedule, how the answers per step are split between members and prompts, and rank).

    python experiments/hyperparameter_survey/scripts/run_one_factor_survey.py            # round-2 plan, 256 tokens
    python experiments/hyperparameter_survey/scripts/run_one_factor_survey.py --max-new-tokens 512 --seeds 1 2
    python experiments/hyperparameter_survey/scripts/run_one_factor_survey.py --dry-run

Runs that differ in population or prompts per step cannot share a generate() call, so they form separate groups.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from egglab.cli import DRY_RUN_ES, add_common_args, build_context, calibrated_group_size, reward_context  # noqa: E402
from egglab.survey import ROUND2_BASE, ROUND2_VARIATIONS, one_factor_plan  # noqa: E402
from egglab.trainer import run_queue  # noqa: E402


def main():
    p = add_common_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    g = p.add_argument_group("survey")
    g.add_argument("--seeds", type=int, nargs="+", default=[1])
    for k in ("population", "prompts_per_step", "rank", "steps", "max_new_tokens", "eval_every"):
        g.add_argument("--" + k.replace("_", "-"), type=int, default=ROUND2_BASE[k])
    g.add_argument("--sigma", type=float, default=ROUND2_BASE["sigma"])
    g.add_argument("--lr", type=float, default=ROUND2_BASE["lr"])
    args = p.parse_args()
    base = {**ROUND2_BASE, **{k: getattr(args, k) for k in ("population", "prompts_per_step", "rank", "steps",
                                                             "max_new_tokens", "eval_every", "sigma", "lr")}}
    variations = ROUND2_VARIATIONS
    if args.dry_run:
        base = {**base, **DRY_RUN_ES}
        variations = [dict(sigma=0.15), dict(lr=0.1), dict(lr=0.1, lr_schedule="cosine"), dict(rank=4)]
    ctx, run_dir = build_context(args, "survey_one_factor")
    queue = one_factor_plan(base, variations, args.seeds)
    s_max, _ = calibrated_group_size(ctx, run_dir, base["population"], base["prompts_per_step"], base["max_new_tokens"],
                                     max(c.get("rank", base["rank"]) for c in queue), args.max_runs_per_group)
    with reward_context(args):
        results = run_queue(ctx, queue, os.path.join(run_dir, "runs.jsonl"), s_max)
    print(f"{len(results)} runs in {os.path.join(run_dir, 'runs.jsonl')}")


if __name__ == "__main__":
    main()
