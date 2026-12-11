"""Training loop. A group of runs is trained in lockstep: every ES step makes ONE generate() call for all members
of all runs in the group, then each run shapes its own fitness and updates its own accumulated delta. Each run is
tested at its best validation checkpoint and appended to a JSON-lines results file, which makes the queue resumable.
"""
import json
import os
import time

import numpy as np
import torch

from .config import DEFAULTS, GROUP_KEYS, full_cfg, lr_at, method_label, run_name, short_label
from .eggroll import MultiRunEggroll
from .generation import generate
from .kernels import KernelSwitch
from .reward import graded_reward, is_correct, score
from .selection import get_selection, shape_fitness
from .utils import bits, peak_gb, reset_peak, unbits


class EsContext:
    def __init__(self, model, tok, train, val, test, run_dir, rows_max=256, long_rows_max=None):
        self.model, self.tok = model, tok
        self.train, self.val, self.test = train, val, test
        self.run_dir = run_dir
        self.log_dir = os.path.join(run_dir, "logs")
        os.makedirs(self.log_dir, exist_ok=True)
        self.rows_max, self.long_rows_max = rows_max, long_rows_max or rows_max
        self.pert = MultiRunEggroll(model)
        self.kernels = KernelSwitch()
        self.base_path = os.path.join(run_dir, "base_evals.json")
        self.base = json.load(open(self.base_path)) if os.path.exists(self.base_path) else {}
        print(f"EGGROLL perturbs {len(self.pert.layers)} linear layers, {self.pert.n_params / 1e9:.2f}B params")

    def eval_models(self, items, max_new_tokens, S=1, use_delta=False, rows_max=None):
        """Greedy Pass@1 of the S models in the current group (or the base model when use_delta=False) on items.
        Questions are length-sorted and chunked so that S x questions <= rows_max."""
        rows_max = rows_max or self.rows_max
        n = len(items)
        order = sorted(range(n), key=lambda k: len(items[k]["input_ids"]), reverse=True)
        q = max(1, rows_max // S)
        correct, fin, ntok = np.zeros((S, n), bool), np.zeros((S, n), bool), np.zeros((S, n))
        comps = [[None] * n for _ in range(S)]
        for st in range(0, n, q):
            chunk = order[st:st + q]
            prompts = [items[k]["input_ids"] for _ in range(S) for k in chunk]
            self.pert.n_rows, self.pert.use_delta, self.pert.use_pert = len(prompts), use_delta, False
            try:
                texts, nt, f = generate(self.model, self.tok, prompts, max_new_tokens)
            finally:
                self.pert.use_delta = False
            for s in range(S):
                for j, k in enumerate(chunk):
                    r = s * len(chunk) + j
                    comps[s][k], ntok[s, k], fin[s, k] = texts[r], nt[r], f[r]
                    correct[s, k] = is_correct(texts[r], items[k]["answer"])
        return [dict(acc=float(correct[s].mean()), correct=correct[s], finished=fin[s], trunc=float(1 - fin[s].mean()),
                     mean_tokens=float(ntok[s].mean()), comps=comps[s]) for s in range(S)]

    def base_eval(self, split, max_new_tokens):
        """Base-model evaluation, cached on disk (per split size and token budget)."""
        items = getattr(self, split)
        key = f"{split}{len(items)}@{max_new_tokens}"
        if key not in self.base:
            rows = self.rows_max if max_new_tokens <= DEFAULTS["max_new_tokens"] else self.long_rows_max
            t0 = time.time()
            r = self.eval_models(items, max_new_tokens, rows_max=rows)[0]
            self.base[key] = dict(acc=r["acc"], trunc=r["trunc"], mean_tokens=r["mean_tokens"], correct=bits(r["correct"]),
                                  finished=bits(r["finished"]), sec=time.time() - t0, example=r["comps"][0][:3000],
                                  kernels=self.kernels.mode)
            with open(self.base_path, "w") as f:
                json.dump(self.base, f)
        b = self.base[key]
        return dict(b, correct=unbits(b["correct"]), finished=unbits(b["finished"]))


def run_group(ctx, cfgs, results_path, long_tokens=None, verbose=True):
    """Trains len(cfgs) runs together (one generate() call per ES step), evaluates each at its best validation
    checkpoint on the test set (and on validation at long_tokens), and appends one JSON line per run."""
    cfgs = [full_cfg(c) for c in cfgs]
    S, c0 = len(cfgs), cfgs[0]
    for c in cfgs:
        assert all(c[k] == c0[k] for k in GROUP_KEYS), "runs in a group must share " + ", ".join(GROUP_KEYS)
    N, M, T, mnt, ee = (c0[k] for k in GROUP_KEYS)
    names, short = [run_name(c) for c in cfgs], [short_label(c) for c in cfgs]
    logf = open(os.path.join(ctx.log_dir, f"group_{time.strftime('%Y%m%d_%H%M%S')}.log"), "w")

    def log(msg, echo=True):
        if verbose and echo:
            print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    base = ctx.base_eval("val", mnt)
    ctx.pert.setup(S)
    noise = [dict(seed=c["seed"], sigma=c["sigma"], rank=c["rank"]) for c in cfgs]
    data_rngs = [np.random.default_rng(c["seed"]) for c in cfgs]        # same prompts for every method at a given seed
    sel_rngs = [np.random.default_rng(c["seed"] + 10_000) for c in cfgs]
    keys = ("train_reward", "train_graded", "train_finished", "train_formatted", "best_member", "drift", "step_rms",
            "updated", "eps", "lr", "diag")
    hist = [{k: [] for k in keys} | {"val": [[0, base["acc"], base["trunc"]]]} for _ in cfgs]
    best = [dict(step=0, acc=base["acc"], delta=None) for _ in cfgs]
    sels = [get_selection(c["selection"]) for c in cfgs]
    state = [sel.init_state(c) for sel, c in zip(sels, cfgs)]
    reset_peak()
    t_group, step_times, gen_times, eval_times = time.time(), [], [], []
    log(f"== group of {S} runs: " + ", ".join(names))
    log(f"step 0 | val {base['acc']:.3f} for all runs (truncated {base['trunc']:.0%})")
    for step in range(1, T + 1):
        t0 = time.time()
        batches = [[ctx.train[k] for k in data_rngs[s].choice(len(ctx.train), size=M, replace=False)] for s in range(S)]
        ctx.pert.sample(noise, step, N)
        prompts = [it["input_ids"] for b in batches for _ in range(N) for it in b]
        ctx.pert.n_rows, ctx.pert.use_delta, ctx.pert.use_pert = len(prompts), True, True
        try:
            texts, ntok, fin = generate(ctx.model, ctx.tok, prompts, mnt)
        finally:
            ctx.pert.use_delta = ctx.pert.use_pert = False
        gen_times.append(time.time() - t0)
        parts = []
        for s, c in enumerate(cfgs):
            off, h = s * N * M, hist[s]
            sc = np.array([score(texts[off + k], batches[s][k % M]["answer"]) for k in range(N * M)], dtype=np.float64)
            Rb, Fm, Cl = (sc[:, j].reshape(N, M) for j in range(3))
            Rg = graded_reward(Rb, Fm, Cl)
            Fi = fin[off:off + N * M].reshape(N, M)
            z, diag = shape_fitness(Rb, Rg, c, state[s], sel_rngs[s])
            lr = lr_at(c, step)
            rms = ctx.pert.update(s, z, lr) if z is not None else 0.0
            for k, v in (("train_reward", Rb.mean()), ("train_graded", Rg.mean()), ("train_finished", Fi.mean()),
                         ("train_formatted", Fm.mean()), ("best_member", Rb.mean(1).max()), ("drift", ctx.pert.drift(s)),
                         ("step_rms", rms), ("updated", z is not None), ("lr", lr), ("diag", diag),
                         ("eps", state[s].get("eps") if sels[s].logs_eps else None)):
                h[k].append(v if isinstance(v, (dict, bool, str)) or v is None else float(v))
            parts.append(f"{short[s]} {Rb.mean():.2f}")
        step_times.append(time.time() - t0)
        log(f"step {step} | train acc: " + "  ".join(parts) + f"  [{step_times[-1]:.0f}s]")
        if step % ee == 0 or step == T:
            te = time.time()
            evs = ctx.eval_models(ctx.val, mnt, S=S, use_delta=True)
            eval_times.append(time.time() - te)
            for s, ev in enumerate(evs):
                hist[s]["val"].append([step, ev["acc"], ev["trunc"]])
                if ev["acc"] > best[s]["acc"]:
                    best[s] = dict(step=step, acc=ev["acc"], delta=ctx.pert.get_delta(s))
                if sels[s].after_validation is not None:
                    sels[s].after_validation(cfgs[s], state[s], best[s]["acc"] - base["acc"])
            log(f"step {step} | VAL: " + "  ".join(f"{short[s]} {ev['acc']:.3f}" for s, ev in enumerate(evs))
                + f"  [{eval_times[-1]:.0f}s]")
    train_minutes, train_peak = (time.time() - t_group) / 60, peak_gb()
    # final evaluation of every run at its best-validation checkpoint
    for s in range(S):
        ctx.pert.set_delta(s, best[s]["delta"])
    te = time.time()
    test = ctx.eval_models(ctx.test, mnt, S=S, use_delta=True)
    test_sec = time.time() - te
    longv = (ctx.eval_models(ctx.val, long_tokens, S=S, use_delta=True, rows_max=ctx.long_rows_max)
             if long_tokens else [None] * S)
    base_test = ctx.base_eval("test", mnt)
    base_long = ctx.base_eval("val", long_tokens) if long_tokens else None
    group = dict(size=S, rows=S * N * M, names=names, sec_per_step=float(np.mean(step_times)),
                 gen_sec_per_step=float(np.mean(gen_times)), eval_sec=float(np.mean(eval_times)), test_sec=test_sec,
                 train_minutes=train_minutes, total_minutes=(time.time() - t_group) / 60, peak_gb=train_peak,
                 kernels=ctx.kernels.mode)
    records = []
    for s, c in enumerate(cfgs):
        h, lv = hist[s], longv[s]
        rec = dict(name=names[s], label=method_label(c), cfg=c, history=h, group=group,
                   val_base=base["acc"], val_best=best[s]["acc"], best_step=best[s]["step"], val_final=h["val"][-1][1],
                   drift_final=h["drift"][-1],
                   test_base=base_test["acc"], test_base_trunc=base_test["trunc"],
                   test_acc=test[s]["acc"], test_trunc=test[s]["trunc"], test_mean_tokens=test[s]["mean_tokens"],
                   test_correct=bits(test[s]["correct"]), test_finished=bits(test[s]["finished"]),
                   example=test[s]["comps"][0][:3000])
        if lv is not None:
            rec.update(long_tokens=long_tokens, long_val_base=base_long["acc"], long_val_base_trunc=base_long["trunc"],
                       long_val_acc=lv["acc"], long_val_trunc=lv["trunc"], long_val_correct=bits(lv["correct"]))
        records.append(rec)
    with open(results_path, "a") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")
    log(f"group done in {group['total_minutes']:.0f} min ({group['sec_per_step']:.0f}s/step, peak {train_peak:.1f} GB); "
        "test: " + "  ".join(f"{short[s]} {test[s]['acc']:.3f}" for s in range(S)) + f"  (base {base_test['acc']:.3f})")
    logf.close()
    del best
    ctx.pert.release()
    return records

def load_results(path):
    if not os.path.exists(path):
        return {}
    out = {}
    with open(path) as f:
        for line in f:
            if line.strip():
                try:
                    r = json.loads(line)
                    out[r["name"]] = r
                except json.JSONDecodeError:      # a line cut off by a crash; that run will simply be redone
                    pass
    return out

def plan_groups(queue, done, s_max):
    """Pending runs in queue order (duplicates removed), chunked into groups of at most s_max compatible runs."""
    seen, pending = set(done), []
    for c in queue:
        n = run_name(c)
        if n not in seen:
            seen.add(n)
            pending.append(full_cfg(c))
    groups = []
    for c in pending:
        key = tuple(c[k] for k in GROUP_KEYS)
        if groups and groups[-1][0] == key and len(groups[-1][1]) < s_max:
            groups[-1][1].append(c)
        else:
            groups.append((key, [c]))
    return [g for _, g in groups]

def run_queue(ctx, queue, results_path, s_max, long_tokens=None):
    """Runs every pending config, s_max at a time. If a group runs out of GPU memory, the group size and the
    evaluation batch are reduced and the queue carries on, so an unattended run does not stop."""
    groups = plan_groups(queue, load_results(results_path), s_max)
    print(f"{sum(map(len, groups))} runs to do in {len(groups)} groups")
    k = 0
    while groups:
        cfgs = groups.pop(0)
        k += 1
        print(f"\n######## group {k}/{k + len(groups)} ({len(cfgs)} runs) started {time.strftime('%H:%M')}")
        try:
            run_group(ctx, cfgs, results_path, long_tokens)
        except torch.cuda.OutOfMemoryError:
            ctx.pert.release()
            min_rows = cfgs[0]["population"] * cfgs[0]["prompts_per_step"]
            if len(cfgs) == 1 and ctx.rows_max <= min_rows:
                raise
            s_max = max(1, len(cfgs) // 2)
            ctx.rows_max = max(min_rows, int(ctx.rows_max * 0.6))
            ctx.long_rows_max = max(min_rows // 2, ctx.rows_max // 2)
            print(f"out of GPU memory: continuing with groups of {s_max} runs and {ctx.rows_max} rows per evaluation call")
            pending = [c for g in [cfgs] + groups for c in g]
            groups = [pending[i:i + s_max] for i in range(0, len(pending), s_max)]
    return load_results(results_path)
