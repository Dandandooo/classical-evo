"""Tables, figures and statistics for the two experiments. CPU only, no model needed.

    python scripts/analyze.py sweep --sweep logs/sigma_sweep.json --out logs/figs
    python scripts/analyze.py train --logs logs/train --tags base,sms --seeds 0,1,2 --out logs/figs

sweep  Experiment A. Per configuration and sigma: population accuracy, collapsed members, reliability (with a bootstrap
       standard error over antithetic pairs). Recommends a training sigma per configuration: the sigma with the highest
       reliability among those that keep population accuracy >= 90% of the unperturbed model and collapse <= 10%.
       Figure: accuracy vs sigma, reliability vs sigma, reliability vs damage (the fair comparison: signal per unit of
       damage, so a method cannot win just by perturbing less).
train  Experiment B. The first tag is the reference (normally base). Per tag: start / final test accuracy over seeds,
       zero-signal steps, minutes per step, peak memory. Then, for each other tag against the reference:
       per-seed final difference, and a paired per-question comparison pooled over seeds (exact McNemar test plus a
       bootstrap interval over questions). Needs the *_eval.json files written by train_sms.py --eval_out."""

import argparse
import csv
import json
import math
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]  # fixed order: a config keeps its color
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#bdbdbd",
                         "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.grid": True, "grid.color": GRID, "grid.linewidth": .6, "axes.axisbelow": True,
                         "figure.dpi": 130, "lines.linewidth": 2, "legend.frameon": False, "font.size": 9})
    return plt


# ----------------------------------------------------------------------------------------------- Experiment A: sweep
def label_of(c):
    a = c.split("_a")[-1]
    return {"base": "Baseline EGGROLL"}.get(c) or (f"Layer + column scaling, alpha {a}" if c.startswith("smscol")
                                                  else f"Column scaling only, alpha {a}" if c.startswith("col_")
                                                  else f"Layer scaling, alpha {a}")


def reliability(R, splits=50, seed=0):
    """Split-half correlation of antithetic pair gaps (same definition as egg.sms.sweep_metrics, fewer splits)."""
    N, P = R.shape
    h, rng, cors = N // 2, np.random.default_rng(seed), []
    for _ in range(splits):
        perm = rng.permutation(P)
        a = R[:h, perm[: P // 2]].mean(1) - R[h:, perm[: P // 2]].mean(1)
        b = R[:h, perm[P // 2:]].mean(1) - R[h:, perm[P // 2:]].mean(1)
        cors.append(np.corrcoef(a, b)[0, 1] if a.std() > 0 and b.std() > 0 else 0.0)
    return float(np.mean(cors))


def reliability_se(R, boots=100, seed=0):
    """Bootstrap standard error of the reliability, resampling antithetic pairs."""
    N = R.shape[0]
    h, rng = N // 2, np.random.default_rng(seed + 1)
    vals = []
    for _ in range(boots):
        j = rng.integers(0, h, h)
        vals.append(reliability(np.concatenate([R[:h][j], R[h:][j]]), splits=20))
    return float(np.std(vals))


def sweep(args):
    import torch
    from egg.sms import sweep_metrics

    with open(args.sweep) as f:
        res = json.load(f)
    r0 = np.array(res["r0"], dtype=float)
    acc0 = r0.mean()
    rows = []
    for key, cell in res["cells"].items():
        R = np.array(cell["R"], dtype=float)
        m = sweep_metrics(torch.tensor(R), torch.tensor(r0))
        m.update(config=cell["config"], sigma=cell["sigma"], reliability_se=reliability_se(R), minutes=cell["minutes"])
        rows.append(m)
    family = lambda c: 0 if c == "base" else 1 if c.startswith("sms_") else 2 if c.startswith("smscol") else 3
    configs = list(dict.fromkeys(r["config"] for r in sorted(rows, key=lambda r: (family(r["config"]), r["config"]))))
    rows.sort(key=lambda r: (configs.index(r["config"]), r["sigma"]))

    print(f"Unperturbed accuracy on the {len(r0)} sweep prompts: {acc0:.3f}  |  population {res['setup']['population']}")
    print(f"{'config':10s} {'sigma':>8s} {'pop acc':>8s} {'drop':>7s} {'collapse':>9s} {'broke':>7s} {'fixed':>7s} "
          f"{'tied pairs':>10s} {'reliability':>15s}")
    for r in rows:
        print(f"{r['config']:10s} {r['sigma']:8.2g} {r['pop_acc']:8.3f} {acc0 - r['pop_acc']:+7.3f} {r['collapse']:9.0%} "
              f"{r['break_rate']:7.1%} {r['fix_rate']:7.1%} {r['tied_pairs']:10.0%} "
              f"{r['reliability']:+8.2f} ± {r['reliability_se']:.2f}")

    if acc0 < 0.2:
        print("\nWARNING: the unperturbed model is almost never right on these prompts, so the sweep cannot measure "
              "damage. Fix the setup first (run the sanity stage; check max_new_tokens).")
    print("\nRecommended training sigma (highest reliability with population accuracy >= 90% of unperturbed and "
          "collapse <= 10%):")
    rec = {}
    for c in configs:
        ok = [r for r in rows if r["config"] == c and r["pop_acc"] >= 0.9 * acc0 and r["collapse"] <= 0.10]
        if ok:
            best = max(ok, key=lambda r: r["reliability"])
            rec[c] = best["sigma"]
            widest = max(r["sigma"] for r in ok)
            print(f"  {c:10s} sigma={best['sigma']:g} (reliability {best['reliability']:+.2f} ± {best['reliability_se']:.2f}); "
                  f"widest safe sigma {widest:g}")
        else:
            print(f"  {c:10s} no sigma passes; use the smallest one swept")
    print("  Differences in reliability smaller than about 2 standard errors are noise.")

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "sweep_table.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["config", "sigma", "acc0", "pop_acc", "pop_acc_se", "collapse", "break_rate",
                                          "fix_rate", "flip", "tied_pairs", "member_std", "reliability",
                                          "reliability_se", "minutes"])
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(args.out, "sweep_recommended_sigma.json"), "w") as f:
        json.dump(rec, f, indent=1)

    plt = style()
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ci, (c, col) in enumerate(zip(configs, COLORS)):
        rs = [r for r in rows if r["config"] == c]
        s = [r["sigma"] for r in rs]
        acc = np.array([r["pop_acc"] for r in rs]); acc_se = np.array([r["pop_acc_se"] for r in rs])
        rel = np.array([r["reliability"] for r in rs]); rel_se = np.array([r["reliability_se"] for r in rs])
        label = label_of(c)
        axes[0].errorbar(s, acc, yerr=acc_se, color=col, marker="o", ms=5, capsize=2, label=label)
        axes[1].errorbar(s, rel, yerr=rel_se, color=col, marker="o", ms=5, capsize=2, label=label)
        axes[2].errorbar(acc0 - acc, rel, yerr=rel_se, color=col, marker="o", ms=5, capsize=2, label=label)
        for x, y, sg in zip(acc0 - acc, rel, s):
            axes[2].annotate(f"{sg:g}", (x, y), textcoords="offset points", xytext=(5, 5 - 9 * ci), fontsize=7, color=MUTED)
    axes[0].axhline(acc0, color=MUTED, lw=1, ls="--"); axes[0].text(min(r["sigma"] for r in rows), acc0, " unperturbed",
                                                                    va="bottom", fontsize=8, color=MUTED)
    for ax in axes[:2]:
        ax.set_xscale("log"); ax.set_xlabel("sigma")
    axes[0].set_ylabel("mean accuracy of perturbed members"); axes[0].set_title("Damage: how much of the model survives", loc="left")
    axes[1].set_ylabel("reliability of pair gaps"); axes[1].set_title("Signal: do pair gaps reproduce?", loc="left")
    axes[2].set_xlabel("accuracy drop vs unperturbed"); axes[2].set_ylabel("reliability of pair gaps")
    axes[2].set_title("Signal per unit of damage (labels = sigma)", loc="left")
    for ax in axes[1:]:
        ax.axhline(0, color=MUTED, lw=1)
    axes[0].legend()
    fig.tight_layout()
    path = os.path.join(args.out, "sweep.png")
    fig.savefig(path)
    print(f"\nWrote {path}, sweep_table.csv, sweep_recommended_sigma.json in {args.out}")


# ---------------------------------------------------------------------------------------------- Experiment B: train
LINE = re.compile(r"^step (\d+) (.*)$")


def parse_log(path):
    train, test = {}, {}
    done = False
    for line in open(path):
        if line.startswith("[done]"):
            done = True
        m = LINE.match(line.strip())
        if not m:
            continue
        kv = m.group(2).split()
        vals = {k: float(v) for k, v in zip(kv[::2], kv[1::2])}
        if "test_reward" in vals:
            test[int(m.group(1))] = vals["test_reward"]
        if "train_reward" in vals:
            train[int(m.group(1))] = vals
    return train, test, done


def mcnemar(b, c):
    """Exact two-sided McNemar p-value for b vs c discordant pairs."""
    n, k = b + c, min(b, c)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)


def train(args):
    tags, seeds = args.tags.split(","), [int(s) for s in args.seeds.split(",")]
    runs = {}
    for t in tags:
        for s in seeds:
            p = os.path.join(args.logs, f"{t}_seed{s}.log")
            if not os.path.exists(p):
                print(f"missing {p}"); continue
            tr, te, done = parse_log(p)
            if not done:
                print(f"not finished, skipped: {p}"); continue
            ev = os.path.join(args.logs, f"{t}_seed{s}_eval.json")
            evals = json.load(open(ev))["evals"] if os.path.exists(ev) else None
            runs[(t, s)] = {"train": tr, "test": te, "evals": evals}
    if not runs:
        sys.exit("no finished runs")

    print(f"{'tag':14s} {'seeds':>5s} {'test start':>10s} {'test final':>16s} {'change':>8s} {'train last 20%':>14s} "
          f"{'zero-signal steps':>17s} {'min/step':>8s} {'peak GB':>7s}")
    summary = {}
    for t in tags:
        rs = [runs[(t, s)] for s in seeds if (t, s) in runs]
        if not rs:
            continue
        last = [r["test"][max(r["test"])] for r in rs]
        first = [r["test"][min(r["test"])] for r in rs]
        n_steps = [len(r["train"]) for r in rs]
        tail = [np.mean([r["train"][k]["train_reward"] for k in sorted(r["train"])[-max(1, n // 5):]]) for r, n in zip(rs, n_steps)]
        zero = [np.mean([r["train"][k].get("member_std", 1) == 0 for k in r["train"]]) for r in rs]
        mins = [r["train"][max(r["train"])]["minutes"] / len(r["train"]) for r in rs if "minutes" in r["train"][max(r["train"])]]
        mem = [max(v.get("mem_gb", 0) for v in r["train"].values()) for r in rs]
        se = np.std(last, ddof=1) / np.sqrt(len(last)) if len(last) > 1 else float("nan")
        summary[t] = last
        print(f"{t:14s} {len(rs):5d} {np.mean(first):10.3f} {np.mean(last):9.3f} ± {se:4.3f} {np.mean(last) - np.mean(first):+8.3f} "
              f"{np.mean(tail):14.3f} {np.mean(zero):17.0%} {np.mean(mins) if mins else float('nan'):8.2f} "
              f"{max(mem):7.1f}")

    ref = tags[0]
    for t in tags[1:]:
        both = [s for s in seeds if (ref, s) in runs and (t, s) in runs]
        if not both:
            continue
        d = [runs[(t, s)]["test"][max(runs[(t, s)]["test"])] - runs[(ref, s)]["test"][max(runs[(ref, s)]["test"])] for s in both]
        print(f"\n{t} minus {ref}, final test accuracy per seed: " + ", ".join(f"seed {s}: {x:+.3f}" for s, x in zip(both, d))
              + f"  | mean {np.mean(d):+.3f}")
        have = [s for s in both if runs[(t, s)]["evals"] and runs[(ref, s)]["evals"]]
        if not have:
            print("  (no *_eval.json files: per-question comparison skipped)")
            continue
        A = np.array([runs[(t, s)]["evals"][str(max(int(k) for k in runs[(t, s)]["evals"]))] for s in have])
        B = np.array([runs[(ref, s)]["evals"][str(max(int(k) for k in runs[(ref, s)]["evals"]))] for s in have])
        b, c = int(((A > .5) & (B <= .5)).sum()), int(((A <= .5) & (B > .5)).sum())
        rng = np.random.default_rng(0)
        diff_q = (A - B).mean(0)  # per question, averaged over seeds
        boot = [diff_q[rng.integers(0, len(diff_q), len(diff_q))].mean() for _ in range(5000)]
        lo, hi = np.percentile(boot, [2.5, 97.5])
        print(f"  per question, pooled over {len(have)} seed(s) x {A.shape[1]} questions: {t} right & {ref} wrong = {b}, "
              f"{ref} right & {t} wrong = {c}, exact McNemar p = {mcnemar(b, c):.3f} (treats seeds as independent, "
              f"so it is optimistic; the interval below is the number to report)")
        print(f"  mean difference {diff_q.mean():+.3f}, 95% bootstrap interval over questions [{lo:+.3f}, {hi:+.3f}]")
        verdict = ("no detectable difference" if lo <= 0 <= hi else f"{t} better" if lo > 0 else f"{ref} better")
        print(f"  -> {verdict} (interval {'includes' if lo <= 0 <= hi else 'excludes'} 0)")

    plt = style()
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 3.8))
    k = args.smooth
    for t, col in zip(tags, COLORS):
        rs = [runs[(t, s)] for s in seeds if (t, s) in runs]
        if not rs:
            continue
        n = min(len(r["train"]) for r in rs)
        tr = np.array([[r["train"][i]["train_reward"] for i in sorted(r["train"])[:n]] for r in rs])
        kk = max(1, min(k, n))
        sm = lambda y: np.convolve(y, np.ones(kk) / kk, mode="valid")
        for y in tr:
            a.plot(np.arange(kk - 1, n), sm(y), color=col, lw=.8, alpha=.3)
        a.plot(np.arange(kk - 1, n), sm(tr.mean(0)), color=col, label=f"{t} ({len(rs)} seeds)")
        steps = sorted(set.intersection(*[set(r["test"]) for r in rs]))
        te = np.array([[r["test"][s] for s in steps] for r in rs])
        m = te.mean(0)
        b.plot(steps, m, color=col, marker="o", ms=5, label=t)
        if len(rs) > 1:
            se = te.std(0, ddof=1) / np.sqrt(len(rs))
            b.fill_between(steps, m - se, m + se, color=col, alpha=.15, lw=0)
    a.set_title(f"Train reward ({k}-step moving average; thin = single seeds)", loc="left")
    b.set_title("Test accuracy (mean over seeds, band = ±1 standard error)", loc="left")
    for ax, yl in ((a, "reward"), (b, "accuracy")):
        ax.set_xlabel("step"); ax.set_ylabel(yl); ax.legend()
    fig.tight_layout()
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "train_" + "_vs_".join(tags) + ".png")
    fig.savefig(path)
    print(f"\nWrote {path}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sweep"); s.add_argument("--sweep", default="logs/sigma_sweep.json"); s.add_argument("--out", default="logs/figs")
    t = sub.add_parser("train"); t.add_argument("--logs", default="logs/train"); t.add_argument("--tags", default="base,sms")
    t.add_argument("--seeds", default="0,1,2"); t.add_argument("--out", default="logs/figs"); t.add_argument("--smooth", type=int, default=10)
    args = ap.parse_args()
    (sweep if args.cmd == "sweep" else train)(args)


if __name__ == "__main__":
    main()
