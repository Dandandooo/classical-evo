"""Lexicase selection inside EGGROLL, and the analysis of the reward it selects on.

EGGROLL throws its population away after every step, so lexicase cannot choose parents. Here it sets the weights
f_i of the EGGROLL update instead: every member is scored on the step's M problems (the cases), lexicase runs a
number of selection events on that score matrix, and each member's selection count is standardized into f_i.
Members that are never selected all get the same, lowest weight. The noise and the step size are unchanged.

Registered rules (use them through cfg["selection"]):
    lexicase       single problems as cases, 0/1 reward, epsilon 0
    mb_lexicase    cases are shuffled mini-batches of lex_batch problems (score = batch mean), 0/1 reward
    eps_lexicase   graded reward, epsilon = lex_epsilon: a number, "auto" (per-case MAD, La Cava et al. 2016)
                   or "anneal" (falls linearly from eps_start to eps_end as the best validation gain reaches eps_gain)
    hybrid         z-score of (1 - lex_blend) * mean fitness + lex_blend * lexicase (automatic epsilon, 0/1 reward);
                   used in the v1 and v2 notebooks
"""
import numpy as np
import pandas as pd

from .analysis import pooled_paired
from .generation import generate
from .reward import graded_reward, score
from .selection import Selection, register, zscore


# ------------------------------------------------------------------ selection
def mad_per_case(F_):
    """Median absolute deviation of each case (column); the default epsilon of La Cava et al. (2016)."""
    return np.median(np.abs(F_ - np.median(F_, axis=0)), axis=0)


def lexicase_counts(F_, n_events=500, epsilon=0.0, batch_size=1, rng=None):
    """Expected selection counts of each member (rows of F_, members x cases, higher is better).

    Each selection event visits the cases in random order and keeps the candidates within epsilon of the best
    remaining candidate on that case (epsilon 0 = plain lexicase); remaining ties share the selection.
    batch_size > 1 is mini-batch lexicase: in every event the cases are shuffled into batches of that size and a
    member's score on a batch is its mean over the batch (a batch of all M cases = elitist truncation selection).
    epsilon: a number, a per-case array, or "auto" (per-case MAD; per-batch MAD for mini-batches)."""
    rng = rng if rng is not None else np.random.default_rng()
    F_ = np.asarray(F_, dtype=np.float64)
    N, M = F_.shape
    counts = np.zeros(N)
    for _ in range(n_events):
        if batch_size > 1:
            nb = M // batch_size
            perm = rng.permutation(M)[:nb * batch_size].reshape(nb, batch_size)
            G = F_[:, perm].mean(2)
            order = np.arange(nb)
        else:
            G, order = F_, rng.permutation(M)
        if isinstance(epsilon, str):
            eps = mad_per_case(G)
        else:
            eps = np.broadcast_to(np.asarray(epsilon, dtype=np.float64), (G.shape[1],))
        cand = np.arange(N)
        for c in order:
            col = G[cand, c]
            cand = cand[col >= col.max() - eps[c] - 1e-12]
            if len(cand) == 1:
                break
        counts[cand] += 1.0 / len(cand)
    return counts


def annealed_eps(cfg, val_gain):
    """Epsilon that tightens as the model improves: eps_start at no gain, eps_end once validation accuracy has
    risen by eps_gain (linear in between). Called with the best validation gain so far, so it only ever tightens."""
    frac = min(1.0, max(0.0, val_gain / cfg["eps_gain"]))
    return cfg["eps_start"] + (cfg["eps_end"] - cfg["eps_start"]) * frac


def _shape_lexicase(Rb, Rg, cfg, state, rng, z_mean):
    return None, lexicase_counts(Rb, cfg["lex_events"], 0.0, 1, rng), {}


def _shape_mb(Rb, Rg, cfg, state, rng, z_mean):
    return None, lexicase_counts(Rb, cfg["lex_events"], 0.0, cfg["lex_batch"], rng), {}


def _shape_eps(Rb, Rg, cfg, state, rng, z_mean):
    eps = state["eps"]
    e = mad_per_case(Rg) if eps == "auto" else float(eps)
    return None, lexicase_counts(Rg, cfg["lex_events"], e, 1, rng), {"eps": float(np.mean(e))}


def _eps_init(cfg):
    return {"eps": cfg["eps_start"] if cfg["lex_epsilon"] == "anneal" else cfg["lex_epsilon"]}


def _eps_after_validation(cfg, state, best_gain):
    if cfg["lex_epsilon"] == "anneal":
        state["eps"] = annealed_eps(cfg, best_gain)


def _eps_suffix(c):
    if c["lex_epsilon"] == "anneal":
        return f"_epsanneal{c['eps_start']:g}-{c['eps_end']:g}-{c['eps_gain']:g}"
    return f"_eps{c['lex_epsilon']}"


def _shape_hybrid(Rb, Rg, cfg, state, rng, z_mean):
    z_lex = zscore(lexicase_counts(Rb, cfg["lex_events"], "auto", 1, rng))
    lam = cfg.get("lex_blend", 0.5)
    parts = [(w, z) for w, z in ((1 - lam, z_mean), (lam, z_lex)) if z is not None]
    return (zscore(sum(w * z for w, z in parts)) if parts else None), None, {}


register(Selection("lexicase", _shape_lexicase, label=lambda c: "lexicase", short=lambda c: "lex"))
register(Selection("mb_lexicase", _shape_mb, label=lambda c: f"mini-batch lexicase B={c['lex_batch']}",
                   short=lambda c: f"mb{c['lex_batch']}", suffix=lambda c: f"_B{c['lex_batch']}"))
register(Selection("eps_lexicase", _shape_eps,
                   label=lambda c: "ε-lexicase, annealed ε" if c["lex_epsilon"] == "anneal" else f"ε-lexicase ε={c['lex_epsilon']}",
                   short=lambda c: f"eps{c['lex_epsilon']}", suffix=_eps_suffix, init_state=_eps_init,
                   after_validation=_eps_after_validation, logs_eps=True))
register(Selection("hybrid", _shape_hybrid, label=lambda c: f"hybrid (blend {c.get('lex_blend', 0.5):g})",
                   short=lambda c: "hyb", suffix=lambda c: f"_blend{c.get('lex_blend', 0.5):g}"))

# ------------------------------------------------------------------ the round-3 study
# Shared settings of every round-3 run (the stable round-2 step size at 512 tokens; see the survey branch).
STUDY_ES = dict(population=16, prompts_per_step=16, rank=4, sigma=1e-3, lr=3.54e-4, lr_schedule="constant",
                steps=40, max_new_tokens=512, eval_every=5)
CORE = [dict(selection="mean"),                                   # EGGROLL baseline (0/1 reward)
        dict(selection="mean_graded"),                            # graded reward: separates reward from selection
        dict(selection="lexicase"),                               # stage 1: one example per case
        dict(selection="mb_lexicase", lex_batch=4),               # stage 2: mini-batches of 4 examples per case
        dict(selection="eps_lexicase", lex_epsilon="auto"),       # stage 3: epsilon = per-case MAD
        dict(selection="eps_lexicase", lex_epsilon="anneal")]     # stage 3: epsilon tightens as validation improves
EXTRAS = [dict(selection="mb_lexicase", lex_batch=2), dict(selection="mb_lexicase", lex_batch=8),
          dict(selection="eps_lexicase", lex_epsilon=0.05), dict(selection="eps_lexicase", lex_epsilon=0.2),
          dict(selection="eps_lexicase", lex_epsilon=0.75)]
CONTROL = dict(selection="shuffle")                               # same step size, no fitness signal
ORDER = ["mean (EGGROLL)", "mean, graded reward", "lexicase", "mini-batch lexicase B=2", "mini-batch lexicase B=4",
         "mini-batch lexicase B=8", "ε-lexicase ε=auto", "ε-lexicase ε=0.05", "ε-lexicase ε=0.2", "ε-lexicase ε=0.75",
         "ε-lexicase, annealed ε", "shuffle control"]


def study_plan(seeds=(1, 2, 3), es=None, priorities=(1, 2, 3, 4)):
    """The round-3 queue by priority: 1 = seed 1 of everything (core, extras, control); 2 and 3 = the core methods
    with seeds 2 and 3; 4 = the extras with seed 2. Drop priorities to finish sooner."""
    es = es or {}
    seeds = list(seeds) + [None] * 3
    w = lambda cfgs, s: [{**es, **c, "seed": s} for c in cfgs]
    plan = {1: w(CORE + EXTRAS + [CONTROL], seeds[0])}
    if seeds[1] is not None:
        plan[2], plan[4] = w(CORE, seeds[1]), w(EXTRAS, seeds[1])
    if seeds[2] is not None:
        plan[3] = w(CORE, seeds[2])
    return [c for p in sorted(plan) if p in priorities for c in plan[p]]


# ------------------------------------------------------------------ reward diagnostics (untrained population)
EPS_GRID = [0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 0.9]


def population_rewards(ctx, items, population=16, sigma=1e-3, rank=4, max_new_tokens=512, seed=0):
    """One untrained EGGROLL population on fixed prompts: correctness C, answer-line flag Fm, closeness Cl and
    finished flag Fi (all members x prompts), plus the unmutated model's correctness."""
    N, n = population, len(items)
    base = ctx.eval_models(items, max_new_tokens)[0]
    ctx.pert.setup(1)
    ctx.pert.sample([dict(seed=seed + 1, sigma=sigma, rank=rank)], 0, N)
    mc = max(1, min(n, ctx.rows_max // N))
    C, Fm, Cl, Fi = (np.zeros((N, n)) for _ in range(4))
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
                C[i, st + j], Fm[i, st + j], Cl[i, st + j] = score(t, chunk[j]["answer"])
                Fi[i, st + j] = fin[k]
    finally:
        ctx.pert.release()
    return dict(base_correct=base["correct"].astype(float).tolist(), C=C.tolist(), Fm=Fm.tolist(), Cl=Cl.tolist(),
                Fi=Fi.tolist())


def case_split(F_, eps):
    """Per case: fraction of members within eps of the best, and the entropy of that pass/fail split (bits)."""
    p = (F_ >= F_.max(0) - np.asarray(eps) - 1e-12).mean(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = -(np.nan_to_num(p * np.log2(p)) + np.nan_to_num((1 - p) * np.log2(1 - p)))
    return p, ent


def selection_stats(F_, C, eps, m=16, reps=20, events=300, seed=1):
    """Lexicase on random m-prompt subsets (as in one ES step): share of members ever selected, and the
    correlation of the lexicase weights with mean fitness (0/1 reward) on the same subset."""
    rng = np.random.default_rng(seed)
    sel, cor = [], []
    for _ in range(reps):
        cols = rng.choice(F_.shape[1], m, replace=False)
        G = F_[:, cols]
        e = mad_per_case(G) if eps == "auto" else eps
        cnt = lexicase_counts(G, events, e, 1, rng)
        sel.append((cnt > 1e-9).mean())
        zc, zm = zscore(cnt), zscore(C[:, cols].mean(1))
        if zc is not None and zm is not None:
            cor.append(np.corrcoef(zc, zm)[0, 1])
    return float(np.mean(sel)), float(np.mean(cor)) if cor else np.nan


def epsilon_table(RD, eps_grid=EPS_GRID, m=16):
    """How the 0/1 and the graded reward split the population at each epsilon. Returns (table, suggested epsilon):
    the suggestion is the epsilon whose pass/fail split is most even on a typical case (highest split entropy)."""
    C, Fm, Cl = (np.array(RD[k]) for k in ("C", "Fm", "Cl"))
    Rg = graded_reward(C, Fm, Cl)
    rows = []
    for name, F_, eps in [("binary", C, 0.0)] + [("graded", Rg, e) for e in eps_grid] + [("graded", Rg, "auto")]:
        e = mad_per_case(F_) if eps == "auto" else eps
        p, ent = case_split(F_, e)
        s_frac, s_cor = selection_stats(F_, C, eps, m=min(m, F_.shape[1]))
        rows.append(dict(reward=name, epsilon=eps if eps != "auto" else f"auto (mean {np.mean(e):.3f})",
                         pass_fraction=p.mean(), informative_cases=((p > 0) & (p < 1)).mean(), split_entropy=ent.mean(),
                         members_selected=s_frac, corr_with_mean=s_cor))
    df = pd.DataFrame(rows)
    grid = df[(df.reward == "graded") & df.epsilon.isin(eps_grid)]
    return df, float(grid.loc[grid.split_entropy.idxmax(), "epsilon"])


def reward_stats(RD, eps_recommended=None):
    """Summary of the untrained population: accuracy of the unmutated model, the members and the best member,
    coverage, how often the per-case MAD is 0, and what wrong answers look like."""
    C, Fm, Cl, Fi = (np.array(RD[k]) for k in ("C", "Fm", "Cl", "Fi"))
    Rg = graded_reward(C, Fm, Cl)
    wrong = C == 0
    st = dict(base_acc=float(np.mean(RD["base_correct"])), population_acc=C.mean(), best_member_acc=C.mean(1).max(),
              coverage=(C.max(0) > 0).mean(), finished=Fi.mean(), has_answer_line=Fm.mean(),
              acc_if_finished=C[Fi > 0].mean() if (Fi > 0).any() else np.nan,
              acc_if_cut_off=C[Fi == 0].mean() if (Fi == 0).any() else np.nan,
              cases_solved_by_none=(C.max(0) == 0).mean(), cases_solved_by_all=(C.min(0) == 1).mean(),
              wrong_with_answer_line=Fm[wrong].mean() if wrong.any() else np.nan,
              wrong_closeness=Cl[wrong & (Fm > 0)].mean() if (wrong & (Fm > 0)).any() else np.nan,
              graded_mean=Rg.mean(), graded_best_member=Rg.mean(1).max(),
              binary_mad_zero=(mad_per_case(C) == 0).mean(), graded_mad_zero=(mad_per_case(Rg) == 0).mean(),
              graded_mad_mean=mad_per_case(Rg).mean())
    if eps_recommended is not None:
        st["eps_recommended"] = eps_recommended
    return {k: float(v) for k, v in st.items()}


# ------------------------------------------------------------------ study tables
def lexicase_summary(df, results, r0=4):
    """Per selection rule at rank r0: test accuracy over seeds, convergence, selection diagnostics and a paired
    comparison with mean fitness on the same test questions, pooled over common seeds."""
    dl = df[df["rank"] == r0]
    methods = [m for m in ORDER if m in set(dl.method)] + sorted(set(dl.method) - set(ORDER))
    summ = dl.groupby("method").agg(
        seeds=("seed", "count"), test_acc=("test_acc", "mean"), test_sd=("test_acc", "std"), test_gain=("test_gain", "mean"),
        val_best=("val_best", "mean"), val_auc=("val_auc", "mean"), steps_to_5=("steps_to_+5", "mean"),
        best_step=("best_step", "mean"), test_cut_off=("test_cut_off", "mean"), informative_pairs=("informative_pairs", "mean"),
        members_selected=("lex_selected_frac", "mean"), top_member_share=("lex_top_share", "mean"),
        corr_with_mean=("corr_with_mean", "mean"), eps_used=("eps_used", "mean")).reindex(methods)
    keep = set(dl.name)
    res = {n: r for n, r in results.items() if n in keep}
    is_base = lambda x: x["label"] == "mean (EGGROLL)"
    for m in methods:
        st = None if m == "mean (EGGROLL)" else pooled_paired(res, is_base, lambda x, m=m: x["label"] == m)
        summ.loc[m, "diff_vs_mean"] = st["diff"] if st else np.nan
        summ.loc[m, "se"] = st["se"] if st else np.nan
        summ.loc[m, "p"] = st["p"] if st else np.nan
        summ.loc[m, "wins_vs_mean"] = st["wins"] if st else ""
    return summ


def plot_test_accuracy(per_run, base_acc, path, order=ORDER):
    """Dot plot of test accuracy per selection rule: one dot per seed, a bar at the mean, the untrained model dashed."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    controls = {"mean (EGGROLL)", "mean, graded reward", "shuffle control"}
    order = [m for m in order if m in set(per_run.method)]
    fig, ax = plt.subplots(figsize=(3.2, 3.0))
    rng = np.random.default_rng(0)
    for k, m in enumerate(order):
        y = len(order) - 1 - k
        v = 100 * per_run.loc[per_run.method == m, "test_acc"].values
        col = "#555555" if m in controls else "#2B6CB0"
        ax.scatter(v, np.full(len(v), y) + rng.uniform(-0.12, 0.12, len(v)), s=9, color=col, alpha=0.55, lw=0, zorder=3)
        ax.plot([v.mean()] * 2, [y - 0.32, y + 0.32], color=col, lw=1.8, zorder=4, solid_capstyle="butt")
    ax.axvline(100 * base_acc, color="#555555", ls="--", lw=0.9, zorder=1)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order[::-1], fontsize=7)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("GSM8K test accuracy (%)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, bbox_inches="tight", dpi=200)
    plt.close(fig)
