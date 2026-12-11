"""Round 3 of the survey: EGGROLL with mean fitness at every perturbation rank, several seeds, 512 tokens.

    python experiments/hyperparameter_survey/scripts/run_rank_survey.py                 # ranks 1..32 x seeds 1,2,3
    python experiments/hyperparameter_survey/scripts/run_rank_survey.py --ranks 1 4 16 --seeds 1
    python experiments/hyperparameter_survey/scripts/run_rank_survey.py --dry-run       # tiny CPU model, 1-2 minutes

Runs are trained in groups that share one generate() call and appended to <results>/<model>/survey/runs.jsonl.
Finished runs are skipped, so the command can simply be started again after an interruption.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from egglab.cli import DRY_RUN_ES, add_common_args, build_context, calibrated_group_size, reward_context  # noqa: E402
from egglab.survey import RANKS, ROUND3_ES, rank_plan  # noqa: E402
from egglab.trainer import run_queue  # noqa: E402


def main():
    p = add_common_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    g = p.add_argument_group("survey")
    g.add_argument("--ranks", type=int, nargs="+", default=RANKS)
    g.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    for k in ("population", "prompts_per_step", "steps", "max_new_tokens", "eval_every"):
        g.add_argument("--" + k.replace("_", "-"), type=int, default=ROUND3_ES[k])
    g.add_argument("--sigma", type=float, default=ROUND3_ES["sigma"])
    g.add_argument("--lr", type=float, default=ROUND3_ES["lr"])
    g.add_argument("--long-tokens", type=int, default=0,
                   help="also re-check each best checkpoint on validation with this budget (0 = off; note that "
                        "these are the questions that chose the checkpoint, so the number is biased upwards)")
    args = p.parse_args()
    es = {k: getattr(args, k) for k in ("population", "prompts_per_step", "steps", "max_new_tokens", "eval_every",
                                        "sigma", "lr")}
    es = {**ROUND3_ES, **es, **(DRY_RUN_ES if args.dry_run else {})}
    ctx, run_dir = build_context(args, "survey")
    queue = rank_plan(args.ranks, args.seeds, es)
    s_max, _ = calibrated_group_size(ctx, run_dir, es["population"], es["prompts_per_step"], es["max_new_tokens"],
                                     max(args.ranks), args.max_runs_per_group)
    with reward_context(args):
        results = run_queue(ctx, queue, os.path.join(run_dir, "runs.jsonl"), s_max, args.long_tokens or None)
    print(f"{len(results)} runs in {os.path.join(run_dir, 'runs.jsonl')}; "
          f"next: python experiments/hyperparameter_survey/scripts/analyze_survey.py --run-dir {run_dir}")


if __name__ == "__main__":
    main()
