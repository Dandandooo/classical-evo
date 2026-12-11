"""Shared command-line plumbing for the scripts: common options, building an EsContext (real model or the tiny
CPU model with --dry-run), the fast-kernel check and the group-size calibration."""
import argparse
import contextlib
import json
import os
import tempfile

import torch

from .bench import calibrate
from .kernels import check_kernels
from .loading import load_data, load_model, results_dir
from .testing import fake_rewards, tiny_setup
from .trainer import EsContext
from .utils import DEVICE

# settings small enough to run a whole study on a CPU in a minute or two (only to check that everything runs)
DRY_RUN_ES = dict(population=4, prompts_per_step=8, sigma=0.3, lr=0.05, steps=6, max_new_tokens=12, eval_every=3)


def add_common_args(p: argparse.ArgumentParser):
    g = p.add_argument_group("model and data")
    g.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    g.add_argument("--dtype", default="float16", help="model weights; the ES update itself is computed in float32")
    g.add_argument("--val-size", type=int, default=200, help="validation questions held out from GSM8K train")
    g.add_argument("--test-size", type=int, default=1319, help="GSM8K test questions (1319 = all)")
    g = p.add_argument_group("running")
    g.add_argument("--results-root", default="classical-evo-results")
    g.add_argument("--max-runs-per-group", type=int, default=12,
                   help="runs trained together in one generate() call; lowered automatically to fit memory")
    g.add_argument("--no-fast-kernels", action="store_true",
                   help="always use the reference linear-attention code (slower, no check needed)")
    g.add_argument("--dry-run", action="store_true",
                   help="tiny random model on CPU with pseudo-random rewards: checks the pipeline, numbers mean nothing")
    return p


def build_context(args, study):
    """Returns (ctx, run_dir). Writes kernel_check.json in run_dir."""
    if args.dry_run:
        tok, model, train, val, test = tiny_setup(n_val=min(args.val_size, 24), n_test=min(args.test_size, 40))
        root = args.results_root if args.results_root != "classical-evo-results" else tempfile.mkdtemp(prefix="egglab_dry_")
        run_dir = results_dir(root, "tiny-random-qwen3.5", study)
    else:
        if "PYTORCH_CUDA_ALLOC_CONF" not in os.environ:
            os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        tok, model = load_model(args.model, args.dtype)
        train, val, test = load_data(tok, args.val_size, args.test_size)
        run_dir = results_dir(args.results_root, args.model, study)
    print(f"train {len(train)}  val {len(val)}  test {len(test)}  results in {os.path.abspath(run_dir)}")
    ctx = EsContext(model, tok, train, val, test, run_dir)
    if args.no_fast_kernels or args.dry_run:
        ctx.kernels.set("reference")
        report = dict(mode="reference", reason="--no-fast-kernels or --dry-run")
    else:
        report = check_kernels(ctx, val, max_new_tokens=256)
    with open(os.path.join(run_dir, "kernel_check.json"), "w") as f:
        json.dump(report, f, indent=1)
    print(f"linear-attention kernels: {ctx.kernels.mode}")
    return ctx, run_dir


def calibrated_group_size(ctx, run_dir, N, M, tokens, r_max, s_cap):
    """Times a full-length ES step for 1 and 2 runs (cached in calibration.json) and sets ctx.rows_max so that
    groups fit in GPU memory. Returns (S_max, calibration dict)."""
    path = os.path.join(run_dir, "calibration.json")
    gpu = torch.cuda.get_device_name(0) if DEVICE == "cuda" else "cpu"
    cal = json.load(open(path)) if os.path.exists(path) else None
    if cal is None or (cal.get("kernels"), cal.get("tokens"), cal.get("gpu"), cal.get("N"), cal.get("M")) != \
            (ctx.kernels.mode, tokens, gpu, N, M):
        print("timing one full-length ES step with 1 and 2 runs...")
        cal = calibrate(ctx, N, M, tokens, r_max, s_cap)
        cal.update(kernels=ctx.kernels.mode, tokens=tokens, gpu=gpu, N=N, M=M)
        with open(path, "w") as f:
            json.dump(cal, f, indent=1)
    s_max = min(cal["S_max"], s_cap)
    ctx.rows_max = s_max * N * M
    ctx.long_rows_max = max(N * M, ctx.rows_max // 2)
    print(f"one ES step ({N * M} rows, {tokens} tokens): {cal['t1']:.0f}s for 1 run, {cal['t2']:.0f}s for 2 runs; "
          f"up to {s_max} runs per group")
    return s_max, cal


def reward_context(args):
    """Pseudo-random rewards in --dry-run (a random model never answers correctly), real rewards otherwise."""
    return fake_rewards() if args.dry_run else contextlib.nullcontext()
