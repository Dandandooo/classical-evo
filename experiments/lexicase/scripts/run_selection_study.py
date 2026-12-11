"""Round 3 of the lexicase study: plain, mini-batch and epsilon-lexicase against mean fitness, the graded-reward
control and the shuffle control, all with the same EGGROLL settings (N 16, M 16, rank 4, sigma 1e-3, 40 steps,
512 tokens). Runs with the same seed see the same noise and the same training problems, so comparisons are paired.

    python experiments/lexicase/scripts/run_selection_study.py                     # every priority, seeds 1 2 3
    python experiments/lexicase/scripts/run_selection_study.py --priorities 1      # one seed of everything
    python experiments/lexicase/scripts/run_selection_study.py --dry-run

Priorities: 1 = seed 1 of all twelve methods; 2, 3 = the six core methods with seeds 2 and 3; 4 = the five extra
settings (B = 2, 8 and epsilon = 0.05, 0.2, 0.75) with seed 2. Finished runs are skipped on a restart.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from egglab.cli import DRY_RUN_ES, add_common_args, build_context, calibrated_group_size, reward_context  # noqa: E402
from egglab.lexicase import STUDY_ES, study_plan  # noqa: E402
from egglab.trainer import run_queue  # noqa: E402


def main():
    p = add_common_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    g = p.add_argument_group("study")
    g.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    g.add_argument("--priorities", type=int, nargs="+", default=[1, 2, 3, 4])
    for k in ("population", "prompts_per_step", "rank", "steps", "max_new_tokens", "eval_every"):
        g.add_argument("--" + k.replace("_", "-"), type=int, default=STUDY_ES[k])
    g.add_argument("--sigma", type=float, default=STUDY_ES["sigma"])
    g.add_argument("--lr", type=float, default=STUDY_ES["lr"])
    g.add_argument("--lex-events", type=int, default=500, help="lexicase selection events per ES step")
    g.add_argument("--long-tokens", type=int, default=0,
                   help="also re-check each best checkpoint on validation with this budget (0 = off; biased upwards, "
                        "because these questions chose the checkpoint)")
    args = p.parse_args()
    es = {**STUDY_ES, **{k: getattr(args, k) for k in ("population", "prompts_per_step", "rank", "steps",
                                                       "max_new_tokens", "eval_every", "sigma", "lr")},
          "lex_events": args.lex_events}
    if args.dry_run:
        es = {**es, **DRY_RUN_ES, "lex_events": 50}
    ctx, run_dir = build_context(args, "lexicase")
    queue = study_plan(args.seeds, es, args.priorities)
    s_max, _ = calibrated_group_size(ctx, run_dir, es["population"], es["prompts_per_step"], es["max_new_tokens"],
                                     es["rank"], args.max_runs_per_group)
    with reward_context(args):
        results = run_queue(ctx, queue, os.path.join(run_dir, "runs.jsonl"), s_max, args.long_tokens or None)
    print(f"{len(results)} runs in {os.path.join(run_dir, 'runs.jsonl')}; "
          f"next: python experiments/lexicase/scripts/analyze_lexicase.py --run-dir {run_dir}")


if __name__ == "__main__":
    main()
