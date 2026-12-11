"""End-to-end run of the training queue on the tiny CPU model with pseudo-random rewards."""
import numpy as np
import pytest

from egglab.analysis import pooled_paired, runs_frame, truncation_frame
from egglab.config import run_name
from egglab.testing import fake_rewards, tiny_setup
from egglab.trainer import EsContext, load_results, run_queue
from egglab.utils import unbits

SMALL = dict(population=4, prompts_per_step=8, sigma=0.3, lr=0.05, steps=4, max_new_tokens=10, eval_every=2)


@pytest.fixture(scope="module")
def finished(tmp_path_factory):
    run_dir = str(tmp_path_factory.mktemp("runs"))
    tok, model, train, val, test = tiny_setup(n_val=12, n_test=20)
    ctx = EsContext(model, tok, train, val, test, run_dir, rows_max=3 * 32)
    path = f"{run_dir}/runs.jsonl"
    queue = [dict(SMALL, selection="mean", seed=1), dict(SMALL, selection="shuffle", seed=1),
             dict(SMALL, selection="mean", seed=2, rank=2), dict(SMALL, selection="mean_graded", seed=1)]
    with fake_rewards():
        results = run_queue(ctx, queue, path, s_max=3)
    return ctx, path, queue, results


def test_every_run_is_recorded(finished):
    ctx, path, queue, results = finished
    assert set(results) == {run_name(c) for c in queue}
    for r in results.values():
        h = r["history"]
        assert len(h["train_reward"]) == SMALL["steps"] and len(h["val"]) == 1 + SMALL["steps"] // SMALL["eval_every"]
        assert len(unbits(r["test_correct"])) == len(ctx.test)
        assert r["drift_final"] > 0 and any(x > 0 for x in h["step_rms"])
        assert 0 <= r["test_acc"] <= 1 and r["group"]["size"] in (1, 3)


def test_same_seed_sees_same_prompts_and_noise(finished):
    """mean and shuffle with seed 1 start from the same model with the same noise and prompts, so their first-step
    rewards must be identical; they diverge only through the update."""
    _, _, _, results = finished
    a = next(r for r in results.values() if r["cfg"]["selection"] == "mean" and r["cfg"]["seed"] == 1)
    b = next(r for r in results.values() if r["cfg"]["selection"] == "shuffle")
    assert a["history"]["train_reward"][0] == b["history"]["train_reward"][0]


def test_queue_resumes_without_redoing_runs(finished):
    ctx, path, queue, results = finished
    before = open(path).read()
    run_queue(ctx, queue, path, s_max=3)
    assert open(path).read() == before


def test_analysis_tables(finished):
    ctx, path, queue, results = finished
    df = runs_frame(results)
    assert len(df) == len(queue) and {"steps_to_+5", "val_auc", "informative_pairs"} <= set(df.columns)
    st = pooled_paired(results, lambda r: r["cfg"]["selection"] == "mean" and r["cfg"]["rank"] == 4,
                       lambda r: r["cfg"]["selection"] == "shuffle")
    assert st["seeds"] == 1 and 0 <= st["p"] <= 1
    base = ctx.base_eval("test", SMALL["max_new_tokens"])
    dt = truncation_frame(results, base["correct"], base["finished"])
    assert np.allclose(dt.contribution_finished + dt.contribution_cut_off, dt.test_gain)
