"""Tables built from a results file (one JSON line per run, written by egglab.trainer.run_group)."""
import numpy as np
import pandas as pd

from .stats import paired_gain
from .utils import unbits

DIAG_KEYS = ("informative_pairs", "lex_selected_frac", "lex_top_share", "corr_with_mean", "split_cases",
             "graded_split_cases", "unique_profiles", "eps")


def convergence(h, base):
    """Iterations to reach +5 / +10 points on validation, to half of the run's best gain, and the mean gain over
    the validation checkpoints (area under the learning curve: rewards improving early and staying improved)."""
    steps = np.array([s for s, _, _ in h["val"]])
    gains = np.array([a for _, a, _ in h["val"]]) - base
    out = {}
    for th in (0.05, 0.10):
        hit = steps[(gains >= th - 1e-9) & (steps > 0)]
        out[f"steps_to_+{int(round(th * 100))}"] = float(hit[0]) if len(hit) else np.nan
    mx = gains.max()
    hit = steps[(gains >= 0.5 * mx) & (steps > 0)] if mx > 0 else []
    out["steps_to_half_best"] = float(hit[0]) if len(hit) else np.nan
    out["val_auc"] = float(gains[1:].mean()) if len(gains) > 1 else np.nan
    return out


def runs_frame(results, plan=None):
    """One row per run. plan: the shared settings of a study; matches_plan says whether a run used them (rank aside)."""
    rows = []
    for r in results.values():
        c, h = r["cfg"], r["history"]
        diag = {k: np.nanmean([d.get(k, np.nan) for d in h["diag"]]) if any(k in d for d in h["diag"]) else np.nan
                for k in DIAG_KEYS}
        row = dict(name=r["name"], method=r["label"], selection=c["selection"], rank=c["rank"], seed=c["seed"],
                   lex_epsilon=str(c["lex_epsilon"]), lex_batch=c["lex_batch"],
                   matches_plan=all(c.get(k) == v for k, v in (plan or {}).items() if k != "rank"),
                   val_base=r["val_base"], val_best=r["val_best"], best_step=r["best_step"], val_final=r["val_final"],
                   test_base=r["test_base"], test_acc=r["test_acc"], test_gain=r["test_acc"] - r["test_base"],
                   base_cut_off=r["test_base_trunc"], test_cut_off=r["test_trunc"], test_tokens=r["test_mean_tokens"],
                   long_val_base=r.get("long_val_base", np.nan), long_val_acc=r.get("long_val_acc", np.nan),
                   drift=r["drift_final"], train_acc_first5=np.mean(h["train_reward"][:5]),
                   train_acc_last5=np.mean(h["train_reward"][-5:]), group_size=r["group"]["size"],
                   group_sec_per_step=r["group"]["sec_per_step"], group_peak_gb=r["group"]["peak_gb"],
                   kernels=r["group"].get("kernels"))
        row["long_val_gain"] = row["long_val_acc"] - row["long_val_base"]
        row.update(convergence(h, r["val_base"]), **{("eps_used" if k == "eps" else k): v for k, v in diag.items()})
        rows.append(row)
    return pd.DataFrame(rows)


def pooled_paired(results, pick_a, pick_b, key="test_correct"):
    """Paired comparison of two run families on the same questions, pooled over the seeds both have.
    The p-value treats seeds as independent, so read it as optimistic."""
    a = {r["cfg"]["seed"]: r for r in results.values() if pick_a(r)}
    b = {r["cfg"]["seed"]: r for r in results.values() if pick_b(r)}
    seeds = sorted(set(a) & set(b))
    if not seeds:
        return None
    g, se, p, up, down = paired_gain(np.concatenate([unbits(a[s][key]) for s in seeds]),
                                     np.concatenate([unbits(b[s][key]) for s in seeds]))
    wins = sum(b[s]["test_acc"] > a[s]["test_acc"] for s in seeds)
    return dict(seeds=len(seeds), diff=g, se=se, p=p, wins=f"{wins}/{len(seeds)}", b_only_right=up, a_only_right=down)


def truncation_frame(results, base_correct, base_finished, group_of=lambda r: r["label"]):
    """Splits every run's test gain into questions the base model finished within the token budget and questions
    it was cut off on. contribution_finished + contribution_cut_off = test_gain. A gain that sits mostly on the
    cut-off questions, together with fewer cut-off answers, means the model learned to finish sooner."""
    A0, F0 = np.asarray(base_correct, bool), np.asarray(base_finished, bool)
    rows = []
    for r in results.values():
        A1, F1 = unbits(r["test_correct"]), unbits(r["test_finished"])
        rows.append(dict(name=r["name"], method=group_of(r), seed=r["cfg"]["seed"], test_gain=A1.mean() - A0.mean(),
                         cut_off_drop=(~F0).mean() - (~F1).mean(),
                         gain_where_base_finished=(A1[F0].mean() - A0[F0].mean()) if F0.any() else np.nan,
                         gain_where_base_cut_off=(A1[~F0].mean() - A0[~F0].mean()) if (~F0).any() else np.nan,
                         contribution_finished=F0.mean() * ((A1[F0].mean() - A0[F0].mean()) if F0.any() else 0),
                         contribution_cut_off=(~F0).mean() * ((A1[~F0].mean() - A0[~F0].mean()) if (~F0).any() else 0),
                         fixed_by_finishing=(~A0 & ~F0 & A1 & F1).mean(),
                         val_gain_at_best=r["val_best"] - r["val_base"],
                         long_val_gain=r.get("long_val_acc", np.nan) - r.get("long_val_base", np.nan)))
    return pd.DataFrame(rows)


def truncation_correlation(dt):
    """Correlation between test gain and the drop in cut-off answers across runs (NaN with fewer than 3 runs)."""
    return float(np.corrcoef(dt.cut_off_drop, dt.test_gain)[0, 1]) if len(dt) > 2 else np.nan
