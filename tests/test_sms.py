"""Logic checks for safe mutation scaling. No model download, CPU only, a few seconds.
Run:  PYTHONPATH=src python tests/test_sms.py      (raises AssertionError on the first failure)"""

import json
import os
import sys
import tempfile
import types

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from datasets import Dataset

from egg import EggrollConfig
from egg.es import LowRankNoise, LowRankPerturbation, SGDUpdate, ZScoreFitness
from egg.rewards import numeric_match
from egg.sms import (ChunkedTrainer, SafeEggrollES, SafeLowRankPerturbation, SafeSGDUpdate, SensitivityProbe, SMSConfig,
                     activation_rms, compute_column_scales, compute_multipliers, get_column_scales, get_sensitivities,
                     sweep_metrics)


class ToyLM(nn.Module):
    """HF call signature. Branch k adds gain_k * Linear_k(h), so layer k's effect on the output is ~gain_k."""

    def __init__(self, V=50, d=32, gains=(1.0, 8.0, 1.0)):
        super().__init__()
        self.emb, self.gains = nn.Embedding(V, d), gains
        self.l1, self.l2, self.l3 = (nn.Linear(d, d, bias=False) for _ in range(3))
        self.lm_head = nn.Linear(d, V, bias=False)

    def forward(self, input_ids, attention_mask=None, use_cache=False, logits_to_keep=1):
        h = self.emb(input_ids)
        h = h + sum(g * l(h) for g, l in zip(self.gains, (self.l1, self.l2, self.l3)))
        return types.SimpleNamespace(logits=self.lm_head(h)[:, -logits_to_keep:])


class FakeTok:
    def pad(self, d, padding_side="left", return_tensors="pt"):
        seqs = d["input_ids"]
        L = max(map(len, seqs))
        return {"input_ids": torch.tensor([[0] * (L - len(s)) + list(s) for s in seqs]),
                "attention_mask": torch.tensor([[0] * (L - len(s)) + [1] * len(s) for s in seqs])}


def ok(msg):
    print("OK ", msg)


def test_multipliers():
    sens, numel = torch.tensor([1.0, 2.0, 4.0, 8.0]), torch.tensor([100., 100., 200., 50.])
    m = compute_multipliers(sens, numel, alpha=1.0, clip=(0.01, 100.))
    assert abs((m * numel).sum().item() / numel.sum().item() - 1) < 1e-5, "param-weighted mean multiplier must be 1"
    assert (m[:-1] > m[1:]).all(), "more sensitive layer -> smaller multiplier"
    assert torch.allclose(m * sens, (m * sens)[0].expand(4), rtol=1e-4), "alpha=1: m * sens is constant"
    assert torch.allclose(compute_multipliers(sens, numel, alpha=0.0), torch.ones(4)), "alpha=0 is the baseline"
    assert torch.isfinite(compute_multipliers(torch.tensor([0.0, float("nan"), 1.0, 2.0]), numel)).all()
    ok("multipliers: weighted mean 1, monotone, alpha=0 == baseline, zero/NaN safe")


def test_probe_and_scaling():
    torch.manual_seed(0)
    model, tok = ToyLM().eval(), FakeTok()
    layers = [model.l1, model.l2, model.l3]
    prompts = [[3, 7, 1, 9, 4, 2], [5, 6, 8, 1]]
    probe = SensitivityProbe(model, tok, layers, prompts, sigma=0.01, pop=4, rank=16, last_k=3)
    s = probe.estimate()
    assert s[1] > 4 * max(s[0], s[2]), f"high-gain layer should be most sensitive, got {s.tolist()}"
    assert torch.allclose(s, probe.estimate()), "probe is deterministic"
    assert not any(l._forward_hooks for l in layers), "probe must remove its hooks"
    mult = compute_multipliers(s, torch.tensor([1024.] * 3))
    after = probe.estimate(mult={l: v.item() for l, v in zip(layers, mult)})
    r0, r1 = (s.max() / s.min()).item(), (after.max() / after.min()).item()
    assert r1 < 0.4 * r0 and r1 < 2.0, f"scaling should equalise the output change ({r0:.1f}x -> {r1:.1f}x)"
    ok(f"probe finds the sensitive layer, leaves no hooks; output-change spread {r0:.1f}x -> {r1:.1f}x after scaling")

    with tempfile.TemporaryDirectory() as d:
        cache = os.path.join(d, "sens.json")
        a, src_a = get_sensitivities(probe, ["l1", "l2", "l3"], cache)
        b, src_b = get_sensitivities(probe, ["l1", "l2", "l3"], cache)
        c, src_c = get_sensitivities(probe, ["x1", "x2", "x3"], cache)  # different layers -> must not reuse
        assert (src_a, src_b, src_c) == ("probe", "cache", "probe") and torch.allclose(a, b)
    ok("sensitivity cache is reused only for an identical probe on the same layers")


def test_hook_and_update():
    N, M, R, sigma = 8, 3, 2, 0.1
    lin = nn.Linear(16, 12, bias=False)
    noise = LowRankNoise(N, R, seed=1, dtype=torch.float32)
    pert = SafeLowRankPerturbation([lin], sigma, R); pert.mult[lin] = 0.37
    A, B = noise.sample(lin); pert.set({lin: (A, B)})
    x = torch.randn(N * M, 5, 16)
    out = lin(x).view(N, M, 5, 12)
    for i in range(N):
        W = lin.weight + 0.37 * sigma / R**0.5 * A[i] @ B[i].T
        assert torch.allclose(out[i], x.view(N, M, 5, 16)[i] @ W.T, atol=1e-5), f"hook mismatch member {i}"
    pert.clear()
    assert torch.allclose(lin(x), x @ lin.weight.T), "cleared hooks must be a no-op"
    pert.remove()
    w, step = torch.randn(N), {}
    for name, up in {"base": SGDUpdate(0.5, R), "on": SafeSGDUpdate(0.5, R, {lin: 0.37}, True),
                     "off": SafeSGDUpdate(0.5, R, {lin: 0.37}, False)}.items():
        w0 = lin.weight.detach().clone(); up({lin: (A, B)}, w)
        step[name] = lin.weight.detach() - w0; lin.weight.data.copy_(w0)
    assert torch.allclose(step["on"], 0.37 * step["base"], atol=1e-6)
    assert torch.allclose(step["off"], step["base"], atol=1e-6)
    ok("hook == W + m*sigma/sqrt(R)*A B^T per member; update = m * baseline step (or baseline with scale_update=False)")


def test_es_lifecycle():
    tok, prompts = FakeTok(), [[3, 7, 1, 9, 4, 2], [5, 6, 8, 1]]
    with tempfile.TemporaryDirectory() as d:
        cfg = SMSConfig(refresh_every=3, report=os.path.join(d, "r.json"), probe_rank=4, probe_last_k=3, probe_pop=4,
                        sens_cache=os.path.join(d, "c.json"))
        es = SafeEggrollES.from_config(ToyLM().to(torch.bfloat16).eval(), tok,
                                       EggrollConfig(population=8, rank=1, sigma=1e-2, lr=1e-2), cfg, prompts)
        assert "lm_head" not in " ".join(es.names) and es.update.mult is es.perturbation.mult
        for _ in range(7):
            es.perturb(); assert es.perturbation.noise
            es.step(torch.randn(8, 2)); assert not es.perturbation.noise and es.current is None
        assert [h["step"] for h in es.history] == [0, 3, 6]
        assert [h["source"] for h in es.history] == ["probe", "probe", "probe"]  # cache only valid at step 0
        assert os.path.exists(cfg.sens_cache) and os.path.getsize(cfg.report) > 0
    ok("SafeEggrollES: refreshes at 0, 3, 6; lm_head untouched; cache + report written; state shared")


def test_learning():
    def run(use_sms, steps=250, seed=0, N=32):
        torch.manual_seed(seed)
        mdl = ToyLM(gains=(1.0, 4.0, 1.0)).eval(); lays = [mdl.l1, mdl.l2, mdl.l3]
        X = torch.randint(1, 50, (16, 6)); tgt = torch.randn(16, 3, 50) * 0.3
        with torch.no_grad():
            loss = lambda: (mdl(input_ids=X, logits_to_keep=3).logits - tgt).pow(2).mean().item()
            l0 = loss()
            pert = SafeLowRankPerturbation(lays, 0.02, 1); up = SafeSGDUpdate(0.05, 1, pert.mult, True)
            if use_sms:
                pr = SensitivityProbe(mdl, FakeTok(), lays, X[:2].tolist(), 0.02, pop=4, rank=8, last_k=3)
                mm = compute_multipliers(pr.estimate(), torch.tensor([float(l.weight.numel()) for l in lays]))
                pert.mult.update({l: v.item() for l, v in zip(lays, mm)})
            noise, fit = LowRankNoise(N, 1, seed, torch.float32), ZScoreFitness()
            for _ in range(steps):
                nz = {l: noise.sample(l) for l in lays}; pert.set(nz)
                y = mdl(input_ids=X.repeat(N, 1), logits_to_keep=3).logits.view(N, 16, 3, 50)
                pert.clear(); up(nz, fit(-(y - tgt).pow(2).mean((1, 2, 3)).view(N, 1)))
            pert.remove()
            return l0, loss()
    for use in (False, True):
        l0, l1 = run(use)
        assert l1 < 0.9 * l0, "ES failed to reduce the toy loss"
    ok("ES still learns with safe mutation scaling (toy regression)")


class StubES:
    def perturb(self): pass
    def step(self, rewards): self.last = rewards


def make_trainer(gen_batch, eval_out="", population=4, M=6, steps=2):
    """ChunkedTrainer without a model: 'generation' echoes the prompt's last token, so reward = (last token == answer)."""
    calls = []

    def generate(ids):
        calls.append(len(ids))
        return [str(x[-1]) for x in ids]

    rows = {"input_ids": [[1, 2, i] for i in range(24)], "answer": [str(i if i % 3 else -1) for i in range(24)]}
    data = Dataset.from_dict(rows)
    args = EggrollConfig(population=population, prompts_per_step=M, steps=steps, eval_every=2, eval_batch_size=10)
    t = ChunkedTrainer.__new__(ChunkedTrainer)
    t.model, t.reward_funcs, t.args, t.train_dataset, t.eval_dataset = None, [numeric_match], args, data, data
    t.es, t.generate, t.gen_batch, t.eval_out, t.evals = StubES(), generate, gen_batch, eval_out, {}
    return t, calls, data


def test_chunked_trainer():
    full, calls_full, data = make_trainer(gen_batch=0)
    chunk, calls_chunk, _ = make_trainer(gen_batch=8)  # 4 members x 2 prompts per call
    batch = data[:6]
    a, b = full.rewards(batch, repeats=4), chunk.rewards(batch, repeats=4)
    assert torch.equal(a, b), "chunked generation must give the same copy-major rewards"
    assert calls_full == [24] and calls_chunk == [8, 8, 8], (calls_full, calls_chunk)
    assert torch.equal(a.view(4, 6)[0], torch.tensor([0., 1., 1., 0., 1., 1.])), "rewards in prompt order per member"
    ok("chunked generation == one big batch, layout preserved")

    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "eval.json")
        t, _, _ = make_trainer(gen_batch=8, eval_out=out, steps=3)
        import io, contextlib
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            t.train()
        log = buf.getvalue()
        saved = json.load(open(out))
        assert sorted(saved["evals"], key=int) == ["0", "2", "3"], saved["evals"].keys()  # final eval at step 3
        assert all(len(v) == 24 for v in saved["evals"].values())
        assert abs(sum(saved["evals"]["3"]) / 24 - float(log.split("step 3 test_reward ")[1].split()[0])) < 1e-3
        assert "member_std" in log and "minutes" in log
    ok("per-question eval file written at every evaluation incl. the final one; log lines carry member_std, minutes")


def test_sweep_metrics():
    g = torch.Generator().manual_seed(0)
    N, P = 32, 40
    r0 = (torch.rand(P, generator=g) < 0.6).double()
    same = r0.expand(N, P).clone()
    m = sweep_metrics(same, r0)
    assert m["flip"] == 0 and m["tied_pairs"] == 1 and m["reliability"] == 0 and m["pop_acc"] == m["acc0"]
    # pairs with a real, consistent advantage: + members solve extra questions, - members lose the same number
    skill = torch.linspace(-0.4, 0.4, N // 2)
    p = (0.5 + torch.cat([skill, -skill])[:, None]).clamp(0, 1).expand(N, P)
    m_sig = sweep_metrics((torch.rand(N, P, generator=g) < p).double(), r0)
    noise = [sweep_metrics((torch.rand(N, P, generator=g) < 0.5).double(), r0)["reliability"] for _ in range(40)]
    noise_mean = sum(noise) / len(noise)  # one noise draw with 16 pairs varies by about +-0.2; the mean must be ~0
    assert m_sig["reliability"] > 0.5 and abs(noise_mean) < 0.1, (m_sig["reliability"], noise_mean)
    broken = torch.zeros(N, P, dtype=torch.double)
    mb = sweep_metrics(broken, r0)
    assert mb["collapse"] == 1 and mb["break_rate"] == 1 and mb["pop_acc"] == 0
    ok(f"sweep metrics: reliability {m_sig['reliability']:.2f} with real pair signal vs {noise_mean:+.2f} (mean) for noise")


def test_column_scales():
    r = torch.tensor([0.1, 1.0, 1.0, 20.0, 3.0])
    assert torch.allclose(compute_column_scales(r, alpha=0.0), torch.ones(5)), "alpha=0 must give all ones"
    for a in (0.5, 1.0):
        c = compute_column_scales(r, alpha=a, clip=(1e-3, 1e3))
        assert abs((c * r).pow(2).sum() / r.pow(2).sum() - 1) < 1e-5, "layer output change must be preserved"
        assert c[3] < c[1] < c[0], "bigger input feature -> smaller factor"
    c1 = compute_column_scales(r, alpha=1.0, clip=(1e-3, 1e3))
    assert torch.allclose(c1 * r, (c1 * r)[0].expand(5), rtol=1e-4), "alpha=1: every feature moves the output equally"
    assert torch.isfinite(compute_column_scales(torch.tensor([0.0, 1.0, 2.0]), 1.0)).all(), "zero features: no inf"
    ok("column factors: alpha=0 == ones, layer output change preserved, monotone, alpha=1 equalises, zero-safe")


def test_column_hook_and_update():
    N, M, R, sigma = 6, 2, 2, 0.1
    lin = nn.Linear(10, 7, bias=False)
    noise = LowRankNoise(N, R, seed=3, dtype=torch.float32)
    A, B = noise.sample(lin)
    c = torch.rand(10) + 0.2
    pert = SafeLowRankPerturbation([lin], sigma, R); pert.mult[lin] = 0.5; pert.col[lin] = c
    pert.set({lin: (A, B)})
    x = torch.randn(N * M, 4, 10)
    out = lin(x).view(N, M, 4, 7)
    for i in range(N):
        W = lin.weight + 0.5 * sigma / R**0.5 * A[i] @ B[i].T @ torch.diag(c)
        assert torch.allclose(out[i], x.view(N, M, 4, 10)[i] @ W.T, atol=1e-5), f"column hook mismatch member {i}"
    pert.col[lin] = torch.ones(10)
    pert.set({lin: (A, B)})
    no_col = SafeLowRankPerturbation([nn.Linear(10, 7, bias=False)], sigma, R)  # reference: same math without columns
    assert torch.allclose(lin(x).view(N, M, 4, 7)[0],
                          x.view(N, M, 4, 10)[0] @ (lin.weight + 0.5 * sigma / R**0.5 * A[0] @ B[0].T).T, atol=1e-5)
    pert.remove(); no_col.remove()
    w, steps = torch.randn(N), {}
    for name, up in {"base": SGDUpdate(0.5, R), "col": SafeSGDUpdate(0.5, R, {lin: 0.5}, True, col={lin: c})}.items():
        w0 = lin.weight.detach().clone(); up({lin: (A, B)}, w)
        steps[name] = lin.weight.detach() - w0; lin.weight.data.copy_(w0)
    assert torch.allclose(steps["col"], 0.5 * steps["base"] * c[None, :], atol=1e-6), "update = m * base step * c_j"
    ok("column hook == W + m*s*A B^T diag(c) per member; ones == no columns; update scaled per column the same way")


def test_activation_rms_finds_outlier_feature():
    torch.manual_seed(0)
    model = ToyLM().eval()
    with torch.no_grad():
        model.emb.weight[:, 5] *= 25.0  # one huge input feature, like the outlier channels of real LLMs
    layers = [model.l1, model.l2, model.l3]
    rms = activation_rms(model, layers, [[3, 7, 1, 9], [5, 6, 8, 1, 2]])
    assert all(r.shape == (32,) for r in rms) and rms[0].argmax().item() == 5, "outlier feature must be found"
    c = compute_column_scales(rms[0], alpha=0.5)
    assert c.argmin().item() == 5, "the outlier feature's column gets the smallest factor"
    with tempfile.TemporaryDirectory() as d:
        cache = os.path.join(d, "col.pt")
        cols, src1 = get_column_scales(model, layers, ["l1", "l2", "l3"], [[3, 7, 1, 9]], 0.5, cache=cache)
        cols2, src2 = get_column_scales(model, layers, ["l1", "l2", "l3"], [[3, 7, 1, 9]], 1.0, cache=cache)
        _, src3 = get_column_scales(model, layers, ["l1", "l2", "l3"], [[9, 9, 9]], 0.5, cache=cache)
        assert (src1, src2, src3) == ("forward passes", "cache", "forward passes"), (src1, src2, src3)
        assert set(cols) == set(layers) and not torch.allclose(cols[model.l1], cols2[model.l1])
    assert not any(l._forward_pre_hooks for l in layers), "activation_rms must remove its hooks"
    ok("activation sizes find an outlier input feature, which gets the smallest column factor; cache reused per prompts")


def test_es_with_columns():
    tok, prompts = FakeTok(), [[3, 7, 1, 9, 4, 2], [5, 6, 8, 1]]
    with tempfile.TemporaryDirectory() as d:
        cfg = SMSConfig(report=os.path.join(d, "r.json"), probe_rank=4, probe_last_k=3, probe_pop=4, col_alpha=0.5,
                        col_cache=os.path.join(d, "c.pt"))
        import io, contextlib
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            es = SafeEggrollES.from_config(ToyLM().eval(), tok, EggrollConfig(population=8, rank=1, sigma=1e-2, lr=1e-2),
                                           cfg, prompts)
            es.perturb(); es.step(torch.randn(8, 2))
        assert es.update.col is es.perturbation.col and len(es.perturbation.col) == 3
        assert "column scaling" in buf.getvalue() and os.path.exists(cfg.col_cache)
        es_off = SafeEggrollES.from_config(ToyLM().eval(), tok, EggrollConfig(population=8, rank=1, sigma=1e-2, lr=1e-2),
                                           SMSConfig(report=os.path.join(d, "r2.json"), probe_rank=4, probe_last_k=3,
                                                     probe_pop=4), prompts)
        assert es_off.perturbation.col == {}, "col_alpha=0 (default) must leave column scaling off"
    ok("training ES: col_alpha > 0 shares one column dict between perturbation and update; default is off")


def test_column_only_config():
    """sigma_sweep's col_a<a> cell: no layer multipliers (mult = {}), only column factors."""
    N, M, R, sigma = 6, 2, 1, 0.05
    lin = nn.Linear(10, 7, bias=False)
    A, B = LowRankNoise(N, R, seed=5, dtype=torch.float32).sample(lin)
    r = torch.rand(10) * 5 + 0.1
    c = compute_column_scales(r, alpha=0.5)
    pert = SafeLowRankPerturbation([lin], sigma, R)
    pert.mult, pert.col = {}, {lin: c}          # exactly what sigma_sweep.py sets for a col_a cell
    pert.set({lin: (A, B)})
    x = torch.randn(N * M, 3, 10)
    out = lin(x).view(N, M, 3, 7)
    for i in range(N):
        W = lin.weight + sigma / R**0.5 * A[i] @ B[i].T @ torch.diag(c)   # multiplier is 1: plain sigma
        assert torch.allclose(out[i], x.view(N, M, 3, 10)[i] @ W.T, atol=1e-5), f"column-only mismatch member {i}"
    assert pert.scale(lin) == LowRankPerturbation([lin], sigma, R).scale(lin), "no layer multiplier -> baseline scale"
    pert.remove()
    assert torch.allclose(lin(x), x @ lin.weight.T, atol=1e-6), "hook removed cleanly"
    import importlib.util
    spec = importlib.util.spec_from_file_location("an", os.path.join(os.path.dirname(__file__), "..", "scripts", "analyze.py"))
    an = importlib.util.module_from_spec(spec); spec.loader.exec_module(an)
    assert an.label_of("col_a0.5") == "Column scaling only, alpha 0.5" and an.label_of("smscol_a0.5").startswith("Layer + column")
    ok("column-only sweep cell: sigma (no layer multiplier) x column factors; hook removes cleanly; labelled correctly")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("all logic checks passed")
