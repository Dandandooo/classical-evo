import numpy as np
import pytest

from egglab.config import DEFAULTS, full_cfg, lr_at, method_label, run_name, short_label
from egglab.reward import graded_reward
from egglab.selection import get_selection, shape_fitness, zscore
from egglab.trainer import plan_groups

F = np.array([[1, 1, 1, 0], [0, 1, 0, 1], [1, 0, 0, 1], [0, 0, 0, 0]], dtype=float)


def test_run_names_and_labels():
    assert run_name({}) == "mean_N16_M16_r4_s0.001_lr0.000354_T40_tok512_seed1"
    assert "_cosine_T40" in run_name(dict(lr_schedule="cosine"))
    assert method_label(dict(selection="shuffle")) == "shuffle control"
    assert short_label(dict(selection="mean", rank=8, seed=2)) == "mean/r8/s2"


def test_plan_groups_dedup_and_split():
    q = [dict(selection="mean", seed=1), dict(selection="shuffle", seed=1), dict(selection="mean", seed=1),
         dict(selection="mean", seed=2, rank=8), dict(selection="mean", seed=3, steps=7)]
    groups = plan_groups(q, {run_name(q[1]): {}}, 2)
    assert [len(g) for g in groups] == [2, 1]          # duplicate dropped, finished run skipped, different steps split


def test_cosine_schedule():
    cfg = full_cfg(dict(lr_schedule="cosine", lr=1.0, steps=10))
    assert lr_at(cfg, 1) == 1.0 and lr_at(cfg, 10) < 0.05


@pytest.mark.parametrize("sel", ["mean", "mean_graded", "shuffle"])
def test_core_rules_give_standardized_weights(sel):
    rng = np.random.default_rng(0)
    Rg = graded_reward(F, np.ones_like(F), np.full_like(F, 0.5))
    z, d = shape_fitness(F, Rg, {**DEFAULTS, "selection": sel}, {}, rng)
    assert z is not None and abs(z.std() - 1) < 1e-9 and abs(z.mean()) < 1e-9
    assert 0 <= d["informative_pairs"] <= 1 and "corr_with_mean" in d
    if sel == "mean":
        assert z[3] == z.min()


def test_shuffle_permutes_mean_weights_and_flat_fitness_skips():
    rng = np.random.default_rng(0)
    zm, _ = shape_fitness(F, F, {**DEFAULTS, "selection": "mean"}, {}, rng)
    zs, _ = shape_fitness(F, F, {**DEFAULTS, "selection": "shuffle"}, {}, rng)
    assert sorted(zs) == sorted(zm)
    assert shape_fitness(np.ones((4, 3)), np.ones((4, 3)), {**DEFAULTS, "selection": "mean"}, {}, rng)[0] is None
    assert zscore([1, 1, 1]) is None


def test_unknown_rule_is_reported():
    with pytest.raises(ValueError):
        get_selection("no_such_rule")
