"""Time and memory of one ES step at each rank (one run on its own, every answer forced to the same length, so
the time does not depend on how long the answers happen to be), plus plain inference for reference.

    python experiments/hyperparameter_survey/scripts/bench_ranks.py --ranks 1 2 4 8 16 32
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

import torch  # noqa: E402

from egglab.bench import bench_ranks  # noqa: E402
from egglab.cli import add_common_args, build_context  # noqa: E402
from egglab.survey import RANKS, bench_frame, full_rank_noise_gb  # noqa: E402
from egglab.utils import DEVICE  # noqa: E402


def main():
    p = add_common_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    p.add_argument("--ranks", type=int, nargs="+", default=RANKS)
    p.add_argument("--population", type=int, default=16)
    p.add_argument("--prompts-per-step", type=int, default=16)
    p.add_argument("--tokens", type=int, default=128, help="forced generation length for the timing")
    p.add_argument("--full-tokens", type=int, default=512, help="budget the time per step is scaled to")
    args = p.parse_args()
    if args.dry_run:
        args.tokens, args.full_tokens, args.population, args.prompts_per_step = 6, 12, 4, 4
    ctx, run_dir = build_context(args, "survey")
    rows = bench_ranks(ctx, args.ranks, args.population, args.prompts_per_step, tokens=args.tokens)
    gpu = torch.cuda.get_device_name(0) if DEVICE == "cuda" else "cpu"
    out = dict(kernels=ctx.kernels.mode, gpu=gpu, tokens=args.tokens, rows=rows,
               full_rank_noise_gb=full_rank_noise_gb(ctx.pert.n_params, args.population,
                                                     torch.finfo(ctx.pert.dtype).bits // 8))
    with open(os.path.join(run_dir, "rank_benchmark.json"), "w") as f:
        json.dump(out, f, indent=1)
    df = bench_frame(rows, args.full_tokens)
    df.to_csv(os.path.join(run_dir, "rank_benchmark.csv"), index=False)
    print(df.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    print(f"full-rank noise for {args.population} members would take {out['full_rank_noise_gb']:.1f} GB")


if __name__ == "__main__":
    main()
