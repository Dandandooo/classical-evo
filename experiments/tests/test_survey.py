"""Survey code: plans, the step-size and drift rule, the mutation probe and the summary tables."""
import json
import math
import os

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn

from egglab.analysis import runs_frame
from egglab.config import run_name
from egglab.eggroll import MultiRunEggroll
from egglab.selection import zscore
from egglab.survey import (RANKS, ROUND2_BASE, ROUND2_VARIATIONS, bench_frame, full_rank_noise_gb, matched_lr,
                           mutation_probe, one_factor_plan, predicted_drift, predicted_step_rms, rank_plan, rank_summary,
                           step_size_check, step_size_frame, token_budget_frame)
from egglab.testing import fake_rewards, tiny_setup
from egglab.trainer import EsContext, run_queue

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "hyperparameter_survey", "results")


def test_plans():
    plan = one_factor_plan()
    assert len(plan) == 1 + len(ROUND2_VARIATIONS) and plan[0] == {**ROUND2_BASE, "seed": 1}
    assert len({run_name(c) for c in plan}) == len(plan), "every variation must have its own run name"
    rp = rank_plan(seeds=(1, 2))
    assert len(rp) == 2 * len(RANKS) and {c["rank"] for c in rp} == set(RANKS)
    assert abs(matched_lr(5e-4, 32, 16) - 3.54e-4) < 1e-6        # the round-3 learning rate keeps the round-2 step


def test_step_size_rule_on_random_fitness():
    """With standardized fitness that carries NO signal, one update moves each weight by lr/sqrt(N) (RMS), and
    T independent updates add up like a random walk: drift = lr*sqrt(T/N)."""
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(256, 256), nn.Linear(256, 256))
    pert = MultiRunEggroll(net, include=r"^\d+$")
    N, lr, T, r = 16, 1e-3, 40, 4
    pert.setup(1)
    rng = np.random.default_rng(0)
    steps = []
    for t in range(1, T + 1):
        pert.sample([dict(seed=1, sigma=1e-3, rank=r)], t, N)
        steps.append(pert.update(0, zscore(rng.standard_normal(N)), lr))
    assert abs(np.mean(steps) / predicted_step_rms(lr, N) - 1) < 0.15
    assert abs(pert.drift(0) / predicted_drift(lr, T, N) - 1) < 0.15
    for h in pert.handles:
        h.remove()


def test_committed_round2_runs_follow_the_rule():
    """The logged round-2 runs (constant learning rate) match the rule: step within 10%, random-walk drift within 6%."""
    df = pd.read_csv(os.path.join(RESULTS, "round2_one_factor_survey.csv"))
    sc = step_size_check(df[df.lr_schedule == "constant"])
    assert sc.step_ratio.between(0.95, 1.10).all() and sc.walk_ratio.between(0.94, 1.06).all()


def test_committed_round1_collapse_threshold():
    """Every round-1 run whose predicted drift reached 1.9e-3 lost at least 15 validation points."""
    r1 = pd.concat([pd.read_csv(os.path.join(RESULTS, f)) for f in ("round1_one_factor_survey.csv",
                                                                     "round1_selection_runs.csv")])
    drift = r1.lr * np.sqrt(r1.steps / r1.population)
    change = r1.val_final - r1.val_base
    assert (change[drift >= 1.9e-3] <= -0.15).all() and (drift >= 1.9e-3).sum() == 8


def test_full_rank_noise_memory():
    assert abs(full_rank_noise_gb(0.4976e9, 16) - 14.83) < 0.05     # Qwen3.5-0.8B's perturbed weights, 16 members


@pytest.fixture(scope="module")
def tiny_ctx(tmp_path_factory):
    tok, model, train, val, test = tiny_setup(n_val=12, n_test=16)
    return EsContext(model, tok, train, val, test, str(tmp_path_factory.mktemp("survey")), rows_max=128)


def test_mutation_probe_runs(tiny_ctx):
    with fake_rewards():
        rows = mutation_probe(tiny_ctx, tiny_ctx.train[:6], sigmas=[0.05, 0.4], population=4, rank=2, max_new_tokens=6)
    assert [r["sigma"] for r in rows] == [0.05, 0.4]
    for r in rows:
        assert 0 <= r["worst_member"] <= r["pop_acc"] <= r["best_member"] <= 1 and 0 <= r["trunc"] <= 1
    assert tiny_ctx.pert.S == 0, "the probe must release its buffers"


def test_token_budget_frame(tiny_ctx):
    df = token_budget_frame(tiny_ctx, [("val", 4), ("val", 8), ("test", 8)])
    assert list(df.tokens) == [4, 8, 8] and df.cut_off.between(0, 1).all()


def test_rank_tables_on_tiny_runs(tiny_ctx, tmp_path):
    es = dict(population=4, prompts_per_step=4, sigma=0.3, lr=0.05, steps=4, max_new_tokens=6, eval_every=2)
    queue = rank_plan(ranks=[1, 4], seeds=(1, 2), es={**es, "lr_schedule": "constant", "rank": 4})
    with fake_rewards():
        results = run_queue(tiny_ctx, queue, str(tmp_path / "runs.jsonl"), s_max=4)
    df = runs_frame(results)
    bench = bench_frame([dict(rank=0, sec_per_token=0.1, update_sec=0, overhead_vs_inference=0, peak_gb=1, noise_mb=0),
                         dict(rank=1, sec_per_token=0.2, update_sec=0.01, overhead_vs_inference=1, peak_gb=1.1, noise_mb=1),
                         dict(rank=4, sec_per_token=0.2, update_sec=0.01, overhead_vs_inference=1, peak_gb=1.2, noise_mb=4)], 6)
    summ = rank_summary(df, results, bench, r0=4)
    assert list(summ.index) == [1, 4] and summ.loc[1, "seeds"] == 2 and np.isnan(summ.loc[4, "p"])
    assert 0 <= summ.loc[1, "p"] <= 1 and summ.loc[1, "wins"].endswith("/2")
    sc = step_size_frame(results)
    assert len(sc) == 4 and (sc.walk_ratio > 0).all()
