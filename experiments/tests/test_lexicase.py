"""Lexicase rules, epsilon annealing, the study plan, the reward diagnostics and agreement with the v3 notebook."""
import json
import os

import numpy as np
import pandas as pd
import pytest

from egglab import testing
from egglab.config import DEFAULTS, full_cfg, method_label, run_name
from egglab.lexicase import (CORE, EXTRAS, annealed_eps, epsilon_table, lexicase_counts, mad_per_case,
                             population_rewards, reward_stats, study_plan)
from egglab.reward import graded_reward
from egglab.selection import shape_fitness
from egglab.trainer import EsContext, run_group

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NB = os.path.join(HERE, "notebooks", "eggroll_lexicase_v3.ipynb")
RESULTS = os.path.join(HERE, "lexicase", "results")
# member 0: generalist (3/4); members 1, 2: 2/4 but the only ones solving case 3; member 3: dominated
F = np.array([[1, 1, 1, 0], [0, 1, 0, 1], [1, 0, 0, 1], [0, 0, 0, 0]], dtype=float)


def test_plain_and_minibatch_lexicase():
    rng = np.random.default_rng(0)
    c = lexicase_counts(F, 2000, 0.0, 1, rng)
    assert c[3] == 0 and c[1] > 0 and c[2] > 0 and abs(c.sum() - 2000) < 1e-6      # specialists survive
    assert lexicase_counts(F, 200, 0.0, 4, rng)[0] == 200                          # one batch of all cases = elitist
    mb = lexicase_counts(F, 2000, 0.0, 2, rng)
    assert mb[3] == 0 and abs(mb.sum() - 2000) < 1e-6


def test_epsilon():
    rng = np.random.default_rng(0)
    G = np.array([[1.0, 0.2], [0.95, 0.3], [0.1, 0.25]])
    assert lexicase_counts(G, 300, 0.0, 1, rng)[2] == 0
    assert lexicase_counts(G, 300, 0.06, 1, rng)[1] == 300 > lexicase_counts(G, 300, 0.0, 1, rng)[1]
    assert lexicase_counts(G, 300, "auto", 1, rng).sum() > 0
    assert np.allclose(mad_per_case(np.array([[0, 1.0], [0, 0.0], [1, 0.0]])), [0, 0])


def test_annealing_only_tightens():
    cfg = full_cfg(dict(eps_start=0.75, eps_end=0.05, eps_gain=0.15))
    assert annealed_eps(cfg, 0.0) == 0.75 and abs(annealed_eps(cfg, 0.3) - 0.05) < 1e-12
    assert 0.05 < annealed_eps(cfg, 0.07) < 0.75 and annealed_eps(cfg, -0.1) == 0.75


@pytest.mark.parametrize("cfg", [dict(selection="lexicase"), dict(selection="mb_lexicase", lex_batch=2),
                                 dict(selection="eps_lexicase", lex_epsilon="auto"),
                                 dict(selection="eps_lexicase", lex_epsilon=0.2), dict(selection="hybrid")])
def test_rules_give_standardized_weights(cfg):
    rng = np.random.default_rng(0)
    Rg = graded_reward(F, np.ones_like(F), np.full_like(F, 0.5))
    c = full_cfg(cfg)
    z, d = shape_fitness(F, Rg, c, {"eps": c["lex_epsilon"]}, rng)
    assert z is not None and abs(z.std() - 1) < 1e-9 and z[3] == z.min()
    if cfg["selection"] != "hybrid":
        assert 0 < d["lex_selected_frac"] <= 1 and 0 < d["lex_top_share"] <= 1


def test_names_labels_and_plan():
    assert run_name(dict(selection="eps_lexicase", lex_epsilon=0.2)) != run_name(dict(selection="eps_lexicase", lex_epsilon="anneal"))
    assert run_name(dict(selection="mb_lexicase", lex_batch=2)).endswith("_B2")
    assert method_label(dict(selection="eps_lexicase", lex_epsilon="anneal")) == "ε-lexicase, annealed ε"
    plan = study_plan(seeds=(1, 2, 3))
    assert len(plan) == len(CORE + EXTRAS) + 1 + 2 * len(CORE) + len(EXTRAS) == 29
    assert len({run_name(c) for c in plan}) == 29


def synthetic_rd(seed=0, n=32, N=16):
    rng = np.random.default_rng(seed)
    C = (rng.random((N, n)) < rng.uniform(0.1, 0.8, n)).astype(float)
    Fm = np.where(C > 0, 1.0, (rng.random((N, n)) < 0.6).astype(float))
    Cl = np.where(Fm > 0, rng.random((N, n)), 0.0)
    Fi = (rng.random((N, n)) < 0.8).astype(float)
    return dict(base_correct=(rng.random(n) < 0.5).astype(float).tolist(), C=C.tolist(), Fm=Fm.tolist(),
                Cl=Cl.tolist(), Fi=Fi.tolist())


def test_epsilon_table_and_stats():
    RD = synthetic_rd()
    table, eps_best = epsilon_table(RD, m=16)
    assert eps_best in (0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 0.9)
    b, g3 = table.iloc[0], table[(table.reward == "graded") & (table.epsilon == 0.3)].iloc[0]
    # a wrong answer is worth at most 0.3, so from epsilon 0.3 the graded reward filters exactly like the 0/1 reward
    assert abs(b.pass_fraction - g3.pass_fraction) < 1e-12 and abs(b.informative_cases - g3.informative_cases) < 1e-12
    st = reward_stats(RD, eps_best)
    assert 0 <= st["population_acc"] <= st["best_member_acc"] <= 1 and 0 <= st["binary_mad_zero"] <= 1


def test_population_rewards_on_tiny_model(tmp_path):
    tok, model, train, val, test = testing.tiny_setup(n_val=8, n_test=8)
    ctx = EsContext(model, tok, train, val, test, str(tmp_path), rows_max=64)
    with testing.fake_rewards():
        RD = population_rewards(ctx, train[:6], population=4, sigma=0.3, rank=2, max_new_tokens=6)
    assert np.array(RD["C"]).shape == (4, 6) and ctx.pert.S == 0
    for h in ctx.pert.handles:
        h.remove()


def test_committed_results_are_consistent():
    runs = pd.read_csv(os.path.join(RESULTS, "round3_per_run.csv"))
    summ = pd.read_csv(os.path.join(RESULTS, "round3_selection_methods.csv")).set_index("method")
    means = runs.groupby("method").test_acc.mean()
    assert len(runs) == 29 and np.allclose(summ.loc[means.index, "test_acc"], means, atol=6e-4)
    assert (summ.loc[summ.index != "mean (EGGROLL)", "diff_vs_mean"] < 0.002).all()     # nothing beats mean fitness


# ---------------------------------------------------------------- agreement with the notebook that ran the study
@pytest.fixture(scope="module")
def nb():
    if not os.path.exists(NB):
        pytest.skip("v3 notebook not found")
    cell = next(c for c in json.load(open(NB))["cells"] if c.get("id") == "c06_lib")
    ns = {"__name__": "nb_lib"}
    exec("".join(cell["source"]), ns)
    return ns


@pytest.mark.parametrize("cfg", [dict(selection="lexicase"), dict(selection="mb_lexicase", lex_batch=4),
                                 dict(selection="eps_lexicase", lex_epsilon="auto"),
                                 dict(selection="eps_lexicase", lex_epsilon=0.05)])
def test_shape_fitness_matches_notebook(nb, cfg):
    R = (np.random.default_rng(3).random((16, 16)) < 0.4).astype(float)
    Rg = graded_reward(R, (np.random.default_rng(5).random(R.shape) < 0.6), np.random.default_rng(4).random(R.shape))
    c = full_cfg(cfg)
    z1, d1 = shape_fitness(R, Rg, c, {"eps": c["lex_epsilon"]}, np.random.default_rng(9))
    z2, d2 = nb["shape_fitness"](R, Rg, {**nb["DEFAULTS"], **c}, {"eps": c["lex_epsilon"]}, np.random.default_rng(9))
    assert np.allclose(z1, z2) and d1.keys() == d2.keys() and all(np.isclose(d1[k], d2[k]) for k in d1)


def test_run_names_match_notebook(nb):
    for c in study_plan(seeds=(1, 2, 3)):
        assert run_name(c) == nb["run_name"](c) and method_label(c) == nb["method_label"](c)


def test_training_with_annealing_matches_notebook(nb, tmp_path):
    small = dict(population=4, prompts_per_step=8, sigma=0.3, lr=0.05, steps=4, max_new_tokens=10, eval_every=2,
                 lex_events=50, eps_gain=0.02)                # a small eps_gain so that epsilon actually anneals
    cfgs = [dict(small, selection="eps_lexicase", lex_epsilon="anneal", seed=1),
            dict(small, selection="mb_lexicase", lex_batch=2, seed=2), dict(small, selection="lexicase", seed=1)]
    out = []
    for impl in ("package", "notebook"):
        tok, model, train, val, test = testing.tiny_setup(n_val=12, n_test=16)
        d = tmp_path / impl
        d.mkdir()
        if impl == "package":
            ctx = EsContext(model, tok, train, val, test, str(d), rows_max=96)
            with testing.fake_rewards():
                recs = run_group(ctx, cfgs, str(d / "runs.jsonl"), verbose=False)
        else:
            nb["score"], nb["is_correct"] = testing.fake_score, testing.fake_is_correct
            ctx = nb["EsContext"](model, tok, train, val, test, str(d), rows_max=96)
            recs = nb["run_group"](ctx, [{**nb["DEFAULTS"], **c} for c in cfgs], str(d / "runs.jsonl"), verbose=False)
        for h in ctx.pert.handles:
            h.remove()
        out.append(recs)
    for a, b in zip(*out):
        assert a["name"] == b["name"] and a["label"] == b["label"]
        assert a["history"]["train_reward"] == b["history"]["train_reward"]
        assert a["history"]["eps"] == b["history"]["eps"]
        assert np.allclose(a["history"]["step_rms"], b["history"]["step_rms"])
        assert a["test_correct"] == b["test_correct"]
    assert out[0][0]["history"]["eps"][0] == 0.75


def test_trainer_calls_after_validation(tmp_path):
    """run_group must hand every rule the best validation gain after each check (this is what anneals epsilon)."""
    from egglab.selection import SELECTIONS, Selection, register
    calls = []

    def after(cfg, state, gain):
        calls.append(gain)
        state["eps"] = annealed_eps(cfg, gain + 0.1)          # pretend a 10-point gain: epsilon must tighten
    register(Selection("recording_rule", lambda Rb, Rg, c, st, rng, zm: (zm, None, {}), label=lambda c: "rec",
                       short=lambda c: "rec", init_state=lambda c: {"eps": c["eps_start"]}, after_validation=after,
                       logs_eps=True))
    try:
        tok, model, train, val, test = testing.tiny_setup(n_val=8, n_test=8)
        ctx = EsContext(model, tok, train, val, test, str(tmp_path), rows_max=64)
        cfg = dict(selection="recording_rule", population=4, prompts_per_step=4, sigma=0.3, lr=0.05, steps=4,
                   max_new_tokens=6, eval_every=2)
        with testing.fake_rewards():
            rec = run_group(ctx, [cfg], str(tmp_path / "runs.jsonl"), verbose=False)[0]
        assert len(calls) == 2
        eps = rec["history"]["eps"]
        assert eps[:2] == [0.75, 0.75] and eps[2] < 0.75, "epsilon logged after the first check must have tightened"
        for h in ctx.pert.handles:
            h.remove()
    finally:
        SELECTIONS.pop("recording_rule", None)
