"""EGGROLL hyperparameter survey: plans, the mutation probe, the step-size and drift rule, the token-budget check
and the summary tables.

The step-size rule. The fitness weights are standardized, so sum_i f_i^2 = N at every step whether or not the
rewards carry any signal, and each entry of A_i B_i^T / sqrt(r) has unit variance. One EGGROLL step therefore
moves each weight by about

    delta = lr / sqrt(N)                     (RMS per weight)

and if successive steps point in unrelated directions, the total change after T steps (the drift) is

    D_T = delta * sqrt(T) = lr * sqrt(T / N).

Drift and sigma are in the same unit (a perturbation from EGGROLL also changes each weight by about sigma in RMS),
so the drift of a training run can be compared directly with the noise scale at which a single random mutation
breaks the model (the mutation probe).
"""
import math

import numpy as np
import pandas as pd

from .analysis import pooled_paired
from .generation import generate
from .reward import is_correct

# ------------------------------------------------------------------ plans
# Round 2 (v2 notebook): one factor at a time around this setting, 256 tokens, one seed.
ROUND2_BASE = dict(selection="mean", population=32, prompts_per_step=4, rank=1, sigma=1e-3, lr=5e-4,
                   lr_schedule="constant", steps=40, max_new_tokens=256, eval_every=10, seed=1)
ROUND2_VARIATIONS = [dict(sigma=5e-4), dict(sigma=2e-3),
                     dict(lr=2.5e-4), dict(lr=1e-3), dict(lr=1e-3, lr_schedule="cosine"),
                     dict(population=16, prompts_per_step=8), dict(population=64, prompts_per_step=2),
                     dict(rank=4)]
# Round 3 (v3 notebook): every rank, three seeds, 512 tokens. lr = 5e-4 * sqrt(16/32) keeps the round-2 step size.
ROUND3_ES = dict(population=16, prompts_per_step=16, rank=4, sigma=1e-3, lr=3.54e-4, lr_schedule="constant",
                 steps=40, max_new_tokens=512, eval_every=5)
RANKS = [1, 2, 4, 8, 16, 32]
PROBE_SIGMAS = [2.5e-4, 5e-4, 1e-3, 2e-3, 4e-3]
TOKEN_BUDGETS = [("val", 256), ("val", 512), ("val", 1024), ("test", 512)]


def one_factor_plan(base=ROUND2_BASE, variations=ROUND2_VARIATIONS, seeds=(1,)):
    """The base setting plus one run per variation (each changes one setting), for every seed."""
    return [{**base, **v, "seed": s} for s in seeds for v in [{}] + list(variations)]


def rank_plan(ranks=RANKS, seeds=(1, 2, 3), es=ROUND3_ES):
    return [{**es, "selection": "mean", "rank": r, "seed": s} for s in seeds for r in ranks]


def matched_lr(lr, population, new_population):
    """Learning rate that keeps the step size lr/sqrt(N) when the population changes."""
    return lr * math.sqrt(new_population / population)


# ------------------------------------------------------------------ step size and drift
def predicted_step_rms(lr, population):
    return lr / math.sqrt(population)


def predicted_drift(lr, steps, population):
    return lr * math.sqrt(steps / population)


def step_size_frame(results):
    """Per run (constant learning rate only): measured mean step and final drift against the rule.
    step_ratio = measured step / (lr/sqrt(N)); walk_ratio = drift / (step * sqrt(T)), which is 1 for a random walk
    and sqrt(T) if every step pointed the same way."""
    rows = []
    for r in results.values():
        c, h = r["cfg"], r["history"]
        if c["lr_schedule"] != "constant":
            continue
        steps = [x for x, u in zip(h["step_rms"], h["updated"]) if u]
        if not steps:
            continue
        T = len(h["step_rms"])
        rows.append(dict(name=r["name"], selection=c["selection"], population=c["population"], lr=c["lr"],
                         rank=c["rank"], steps=T, step_rms=float(np.mean(steps)), drift_final=r["drift_final"]))
    return step_size_check(pd.DataFrame(rows))


def step_size_check(df):
    """Adds predicted values and ratios to a frame with columns lr, population, steps, step_rms, drift_final
    (works for v3 records via step_size_frame and for the v2 survey_table.csv, where steps defaults to 40)."""
    df = df.copy()
    if "steps" not in df:
        df["steps"] = 40
    df["pred_step_rms"] = df.lr / np.sqrt(df.population)
    df["step_ratio"] = df.step_rms / df.pred_step_rms
    df["pred_drift"] = df.lr * np.sqrt(df.steps / df.population)
    df["walk_ratio"] = df.drift_final / (df.step_rms * np.sqrt(df.steps))
    return df


# ------------------------------------------------------------------ mutation probe
def mutation_probe(ctx, items, sigmas=PROBE_SIGMAS, population=32, rank=1, seed=0, max_new_tokens=256):
    """Accuracy of random EGGROLL mutations of the UNTRAINED model on fixed prompts, with no training. The same
    directions are used at every sigma, so only the size of the mutation changes. Returns one dict per sigma."""
    N, n = population, len(items)
    base = ctx.eval_models(items, max_new_tokens)[0]
    rows = []
    for s in sigmas:
        ctx.pert.setup(1)
        ctx.pert.sample([dict(seed=seed + 1, sigma=s, rank=rank)], 0, N)
        R, fins = np.zeros((N, n)), []
        mc = max(1, min(n, ctx.rows_max // N))
        try:
            for st in range(0, n, mc):
                chunk = items[st:st + mc]
                prompts = [it["input_ids"] for _ in range(N) for it in chunk]
                ctx.pert.n_rows, ctx.pert.use_delta, ctx.pert.use_pert = len(prompts), True, True
                try:
                    texts, _, fin = generate(ctx.model, ctx.tok, prompts, max_new_tokens)
                finally:
                    ctx.pert.use_delta = ctx.pert.use_pert = False
                for k, t in enumerate(texts):
                    i, j = divmod(k, len(chunk))
                    R[i, st + j] = is_correct(t, chunk[j]["answer"])
                fins.append(fin)
        finally:
            ctx.pert.release()
        per_member = R.mean(1)
        rows.append(dict(sigma=s, base_acc=base["acc"], pop_acc=float(R.mean()), best_member=float(per_member.max()),
                         worst_member=float(per_member.min()), member_std=float(per_member.std()),
                         split_cases=float(((R.max(0) > 0) & (R.min(0) == 0)).mean()),
                         trunc=float(1 - np.concatenate(fins).mean())))
        print({k: (f"{v:g}" if k == "sigma" else round(v, 3)) for k, v in rows[-1].items()}, flush=True)
    return rows


# ------------------------------------------------------------------ token budget
def token_budget_frame(ctx, budgets=TOKEN_BUDGETS):
    """The untrained model at several answer budgets: accuracy, share of answers cut off, and accuracy separately
    for finished and cut-off answers. Uses ctx.base_eval, so every evaluation is cached in base_evals.json."""
    rows = []
    for split, tokens in budgets:
        b = ctx.base_eval(split, tokens)
        fin, cor = b["finished"], b["correct"]
        rows.append(dict(split=split, tokens=tokens, accuracy=b["acc"], cut_off=b["trunc"],
                         acc_if_finished=cor[fin].mean() if fin.any() else np.nan,
                         acc_if_cut_off=cor[~fin].mean() if (~fin).any() else np.nan,
                         mean_tokens=b["mean_tokens"], minutes=b["sec"] / 60))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ rank survey tables
def bench_frame(bench_rows, tokens):
    """Rank benchmark rows (egglab.bench.bench_ranks) with time scaled to a full step of `tokens` tokens."""
    df = pd.DataFrame(bench_rows)
    df["sec_per_step_single_run"] = df.sec_per_token * tokens + df.update_sec
    return df


def full_rank_noise_gb(n_params, population, bytes_per_number=2):
    """Memory that full-rank noise for the whole population would need (one dense matrix per member)."""
    return population * n_params * bytes_per_number / 2**30


def rank_summary(df, results, bench=None, r0=4):
    """Per rank (mean fitness runs): test accuracy over seeds, convergence, cost, and a paired comparison with
    rank r0 on the same test questions (pooled over common seeds; the p-value treats seeds as independent)."""
    dr = df[df.selection == "mean"]
    summ = dr.groupby("rank").agg(
        seeds=("seed", "count"), test_acc=("test_acc", "mean"), test_sd=("test_acc", "std"), test_gain=("test_gain", "mean"),
        val_best=("val_best", "mean"), val_auc=("val_auc", "mean"), steps_to_5=("steps_to_+5", "mean"),
        steps_to_10=("steps_to_+10", "mean"), steps_to_half_best=("steps_to_half_best", "mean"),
        best_step=("best_step", "mean"), test_cut_off=("test_cut_off", "mean"), drift=("drift", "mean"))
    if bench is not None:
        b = bench[bench["rank"] > 0].set_index("rank")
        for col in ("sec_per_step_single_run", "overhead_vs_inference", "peak_gb", "noise_mb"):
            summ[col] = [b.loc[r, col] if r in b.index else np.nan for r in summ.index]
        summ["minutes_to_+5_single_run"] = summ.steps_to_5 * summ.sec_per_step_single_run / 60
    keep = set(dr.name)
    res = {n: r for n, r in results.items() if n in keep}
    for r in summ.index:
        st = None if r == r0 else pooled_paired(
            res, lambda x: x["cfg"]["selection"] == "mean" and x["cfg"]["rank"] == r0,
            lambda x, r=r: x["cfg"]["selection"] == "mean" and x["cfg"]["rank"] == r)
        summ.loc[r, f"diff_vs_rank{r0}"] = st["diff"] if st else np.nan
        summ.loc[r, "p"] = st["p"] if st else np.nan
        summ.loc[r, "wins"] = st["wins"] if st else ""
    return summ


def plot_rank_survey(df, results, summ, path):
    """Four panels: test accuracy, validation gain over training, steps to a gain, cost per step."""
    import matplotlib
    import matplotlib.pyplot as plt
    dr = df[df.selection == "mean"]
    ranks = list(summ.index)
    fig, ax = plt.subplots(2, 2, figsize=(14, 9))
    a = ax[0, 0]
    a.scatter(dr["rank"], dr.test_acc, color="k", s=14, zorder=3)
    a.errorbar(ranks, summ.test_acc, yerr=summ.test_sd.fillna(0), marker="o", capsize=3, label="mean over seeds")
    a.axhline(dr.test_base.iloc[0], color="k", ls="--", lw=1, label="base model")
    a.set(xscale="log", xticks=ranks, xticklabels=ranks, title="GSM8K test accuracy vs. perturbation rank",
          xlabel="rank r", ylabel="Pass@1")
    a.legend(fontsize=8)
    a = ax[0, 1]
    cmap = plt.get_cmap("viridis")
    for k, r in enumerate(ranks):
        hs = [results[n]["history"]["val"] for n in dr[dr["rank"] == r].name]
        g = np.mean([[acc - h[0][1] for _, acc, _ in h] for h in hs], 0)
        a.plot([s for s, _, _ in hs[0]], g * 100, marker="o", ms=3, color=cmap(k / max(1, len(ranks) - 1)), label=f"rank {r}")
    a.axhline(0, color="k", lw=1)
    a.set(title="Validation gain over training (mean over seeds)", xlabel="ES step", ylabel="points over base")
    a.legend(fontsize=8)
    a = ax[1, 0]
    x = np.arange(len(ranks))
    for off, col, lab in [(-0.2, "steps_to_5", "+5 points"), (0.2, "steps_to_10", "+10 points")]:
        vals = summ[col].values
        a.bar(x + off, np.nan_to_num(vals, nan=0), width=0.38, label=lab)
        for xi, v in zip(x, vals):
            if np.isnan(v):
                a.text(xi + off, 0.5, "not\nreached", ha="center", fontsize=7)
    a.set(xticks=x, xticklabels=ranks, title="ES steps to reach a validation gain", xlabel="rank r",
          ylabel="ES steps")
    a.legend(fontsize=8)
    a = ax[1, 1]
    if "sec_per_step_single_run" in summ:
        a.plot(ranks, summ.sec_per_step_single_run, marker="o", color="tab:blue")
        a.set(xscale="log", xticks=ranks, xticklabels=ranks, xlabel="rank r", ylabel="seconds per ES step (one run)",
              title="Cost per ES step")
        a2 = a.twinx()
        a2.plot(ranks, summ.peak_gb, marker="s", color="tab:red")
        a2.set_ylabel("peak GPU memory, GB (one run)", color="tab:red")
    for a_ in ax.flat:
        a_.grid(alpha=.3)
        a_.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
