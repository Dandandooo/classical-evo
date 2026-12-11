"""The package must behave exactly like the library cell of the v3 notebook that produced the reported results.
Runs the notebook's own code next to the package on the tiny CPU model and compares the outputs."""
import json
import os

import numpy as np
import pytest
import torch

from egglab import testing
from egglab.config import full_cfg, run_name
from egglab.reward import graded_reward, score
from egglab.selection import shape_fitness
from egglab.trainer import EsContext, run_group

NB = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "notebooks", "eggroll_lexicase_v3.ipynb")
SMALL = dict(population=4, prompts_per_step=8, sigma=0.3, lr=0.05, steps=4, max_new_tokens=10, eval_every=2)


@pytest.fixture(scope="module")
def nb():
    if not os.path.exists(NB):
        pytest.skip("v3 notebook not found")
    cell = next(c for c in json.load(open(NB))["cells"] if c.get("id") == "c06_lib")
    ns = {"__name__": "nb_lib"}
    exec("".join(cell["source"]), ns)
    return ns


def test_reward_functions_match(nb):
    for text, gold in [("#### 7", "7"), ("#### 9", "6"), ("answer 12", "12"), ("\\boxed{3.50}", "3.5"), ("", "1")]:
        assert score(text, gold) == nb["score"](text, gold)
    args = ([1, 0, 0, 1], [1, 1, 0, 0], [1.0, 0.3, 0.9, 0.0])
    assert np.array_equal(graded_reward(*args), nb["graded_reward"](*args))


@pytest.mark.parametrize("sel", ["mean", "mean_graded", "shuffle"])
def test_shape_fitness_matches(nb, sel):
    R = (np.random.default_rng(3).random((8, 6)) < 0.4).astype(float)
    Rg = graded_reward(R, np.ones_like(R), np.random.default_rng(4).random(R.shape))
    cfg = full_cfg(dict(selection=sel))
    z1, d1 = shape_fitness(R, Rg, cfg, {}, np.random.default_rng(9))
    z2, d2 = nb["shape_fitness"](R, Rg, {**nb["DEFAULTS"], **cfg}, {"eps": cfg["lex_epsilon"]}, np.random.default_rng(9))
    assert np.allclose(z1, z2) and d1.keys() == d2.keys() and all(np.isclose(d1[k], d2[k]) for k in d1)


def test_run_names_match(nb):
    for c in [dict(), dict(rank=8, seed=3), dict(lr_schedule="cosine", lr=1e-3), dict(selection="shuffle")]:
        assert run_name(c) == nb["run_name"](c)


def test_training_group_matches(nb, tmp_path):
    cfgs = [dict(SMALL, selection="mean", seed=1), dict(SMALL, selection="shuffle", seed=2, rank=2)]
    out = []
    for impl in ("package", "notebook"):
        tok, model, train, val, test = testing.tiny_setup(n_val=12, n_test=16)
        d = tmp_path / impl
        d.mkdir()
        if impl == "package":
            ctx = EsContext(model, tok, train, val, test, str(d), rows_max=64)
            with testing.fake_rewards():
                recs = run_group(ctx, cfgs, str(d / "runs.jsonl"), verbose=False)
        else:
            nb["score"], nb["is_correct"] = testing.fake_score, testing.fake_is_correct
            ctx = nb["EsContext"](model, tok, train, val, test, str(d), rows_max=64)
            recs = nb["run_group"](ctx, [{**nb["DEFAULTS"], **c} for c in cfgs], str(d / "runs.jsonl"), verbose=False)
            for h in ctx.pert.handles:
                h.remove()
        out.append(recs)
    for a, b in zip(*out):
        assert a["name"] == b["name"]
        assert a["history"]["train_reward"] == b["history"]["train_reward"]
        assert np.allclose(a["history"]["step_rms"], b["history"]["step_rms"])
        assert a["test_correct"] == b["test_correct"] and a["val_best"] == b["val_best"]
        assert abs(a["drift_final"] - b["drift_final"]) < 1e-12
