"""Timing and memory: group-size calibration, run-time estimates and the per-rank cost benchmark."""
import math
import time

import numpy as np
import torch

from .generation import generate
from .utils import DEVICE, free_memory, peak_gb, reset_peak, sync


def _bench_step(ctx, S, N, M, rank, tokens, reps=1):
    """Times one forced-length ES generation (+ the update) for S runs; returns seconds and peak GB."""
    ctx.pert.setup(S)
    ctx.pert.sample([dict(seed=0, sigma=1e-3, rank=rank)] * S, 0, N)
    pool = ctx.train[:M]
    prompts = [it["input_ids"] for _ in range(S) for _ in range(N) for it in pool]
    free_memory()
    reset_peak()
    times = []
    for _ in range(reps):
        sync()
        t0 = time.time()
        ctx.pert.n_rows, ctx.pert.use_delta, ctx.pert.use_pert = len(prompts), True, True
        try:
            generate(ctx.model, ctx.tok, prompts, tokens, min_new_tokens=tokens)
        finally:
            ctx.pert.use_delta = ctx.pert.use_pert = False
        sync()
        times.append(time.time() - t0)
    sync()
    t0 = time.time()
    for s in range(S):
        ctx.pert.update(s, np.random.default_rng(0).standard_normal(N), 0.0)    # lr 0: full cost, no change
    sync()
    out = dict(gen_sec=min(times), update_sec=time.time() - t0, peak_gb=peak_gb(), **ctx.pert.buffer_bytes())
    ctx.pert.release()
    return out

def calibrate(ctx, N, M, tokens, r_max, s_cap, mem_frac=0.8):
    """Measures a full-length ES step for 1 and 2 runs and derives how many runs fit in one group."""
    if DEVICE != "cuda":
        b1 = _bench_step(ctx, 1, N, M, r_max, min(tokens, 8))
        return dict(S_max=min(s_cap, 3), rows_max=min(s_cap, 3) * N * M, t1=b1["gen_sec"], t2=b1["gen_sec"] * 1.1,
                    u1=b1["update_sec"], peak1=0.0, peak2=0.0, total_gb=0.0, per_run_gb=0.0)
    b1 = _bench_step(ctx, 1, N, M, r_max, tokens)
    total = torch.cuda.get_device_properties(0).total_memory / 2**30
    try:
        b2 = _bench_step(ctx, 2, N, M, r_max, tokens)
    except torch.cuda.OutOfMemoryError:
        ctx.pert.release()
        return dict(S_max=1, rows_max=N * M, t1=b1["gen_sec"], t2=2 * b1["gen_sec"], u1=b1["update_sec"],
                    peak1=b1["peak_gb"], peak2=float("nan"), total_gb=total, per_run_gb=float("nan"))
    per_run = max(b2["peak_gb"] - b1["peak_gb"], 0.25)
    fixed = b1["peak_gb"] - per_run
    s_max = int(max(1, min(s_cap, (mem_frac * total - fixed) // per_run)))
    return dict(S_max=s_max, rows_max=s_max * N * M, t1=b1["gen_sec"], t2=b2["gen_sec"], u1=b1["update_sec"],
                peak1=b1["peak_gb"], peak2=b2["peak_gb"], total_gb=total, per_run_gb=per_run)

def step_seconds(cal, rows, N, M):
    """Linear model of one generate() call's time in the number of rows, from the two calibration points."""
    per = N * M
    return cal["t1"] + (rows - per) / per * (cal["t2"] - cal["t1"])

def bench_ranks(ctx, ranks, N, M, tokens=128):
    """Per-run cost of one ES step at each rank (single run, forced length), plus plain inference for reference."""
    rows = []
    pool = ctx.train[:M]
    prompts = [it["input_ids"] for _ in range(N) for it in pool]
    free_memory()
    reset_peak()
    times = []
    for _ in range(2):
        sync()
        t0 = time.time()
        generate(ctx.model, ctx.tok, prompts, tokens, min_new_tokens=tokens)
        sync()
        times.append(time.time() - t0)
    rows.append(dict(config="inference only", rank=0, gen_sec=min(times), update_sec=0.0, peak_gb=peak_gb(),
                     noise_mb=0.0, update_gb=0.0))
    for r in ranks:
        b = _bench_step(ctx, 1, N, M, r, tokens, reps=2)
        rows.append(dict(config=f"rank {r}", rank=r, gen_sec=b["gen_sec"], update_sec=b["update_sec"], peak_gb=b["peak_gb"],
                         noise_mb=b["noise"] / 2**20, update_gb=b["update"] / 2**30))
        print(rows[-1], flush=True)
    for r in rows:
        r["sec_per_token"] = r["gen_sec"] / tokens
        r["overhead_vs_inference"] = r["gen_sec"] / rows[0]["gen_sec"] - 1
    return rows


def estimate_hours(cal, groups, es, n_val, n_test, rows_max, long_rows_max, long_tokens=None):
    """Rough wall time for a list of groups (from plan_groups), using the calibration's linear time model."""
    N, M, T, ee = es["population"], es["prompts_per_step"], es["steps"], es["eval_every"]
    sec = lambda rows: max(0.5 * cal["t1"], step_seconds(cal, rows, N, M))
    total = 0.0
    for g in groups:
        S = len(g)
        val_rows, test_rows = S * n_val, S * n_test
        total += T * (sec(S * N * M) + S * cal["u1"])
        total += (T // ee) * math.ceil(val_rows / rows_max) * sec(min(val_rows, rows_max))
        total += math.ceil(test_rows / rows_max) * sec(min(test_rows, rows_max))
        if long_tokens:
            total += (math.ceil(val_rows / long_rows_max) * sec(min(val_rows, long_rows_max))
                      * long_tokens / es["max_new_tokens"])
    return total / 3600
