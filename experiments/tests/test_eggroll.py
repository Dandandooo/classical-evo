"""MultiRunEggroll: the hooks must reproduce explicitly perturbed weights for every member of every run, and the
update must match the closed-form EGGROLL step (same checks as section 4 of the v3 notebook)."""
import math

import numpy as np
import pytest
import torch
import torch.nn as nn

from egglab.eggroll import MultiRunEggroll


def tiny_net():
    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([nn.Linear(8, 6), nn.Linear(6, 5, bias=False)])

        def forward(self, x):
            return self.layers[1](self.layers[0](x))
    return Tiny().to(dtype=torch.float32)


@pytest.fixture
def setup():
    torch.manual_seed(0)
    net = tiny_net()
    pert = MultiRunEggroll(net)
    S, N, M, T = 3, 4, 3, 2
    runs = [dict(seed=5, sigma=0.1, rank=1), dict(seed=7, sigma=0.2, rank=3), dict(seed=5, sigma=0.1, rank=1)]
    pert.setup(S)
    D1 = torch.randn(8, 6) * 0.05                   # run 1 already has an update (in x out)
    pert.D[0][1].copy_(D1)
    pert.sample(runs, step=3, N=N)
    yield net, pert, runs, D1, (S, N, M, T)
    for h in pert.handles:
        h.remove()


def test_hook_matches_explicit_weights(setup):
    net, pert, runs, D1, (S, N, M, T) = setup
    L0 = net.layers[0]
    W0, b0 = L0.weight.detach().clone(), L0.bias.detach().clone()
    P = N // 2
    x = torch.randn(S * N * M, T, 8)
    pert.n_rows, pert.use_delta, pert.use_pert = S * N * M, True, True
    y = L0(x)
    pert.use_delta = pert.use_pert = False
    for s in range(S):
        rs, sc = runs[s]["rank"], runs[s]["sigma"] / math.sqrt(runs[s]["rank"])
        for i in range(N):
            p, sign = i // 2, (1 if i % 2 == 0 else -1)
            A, B = pert.A[0][s * P + p, :, :rs], pert.B[0][s * P + p, :, :rs] / sc
            W = W0 + (D1.T if s == 1 else 0) + sign * sc * A @ B.T
            rows = slice(s * N * M + i * M, s * N * M + (i + 1) * M)
            assert torch.allclose(y[rows], x[rows] @ W.T + b0, atol=1e-4), f"run {s} member {i}"
    assert torch.equal(pert.A[0][:P], pert.A[0][2 * P:]), "equal seeds must give identical noise"
    assert float(pert.A[0][:P, :, 1:].abs().sum()) == 0, "padded rank columns must stay zero"
    assert torch.allclose(L0(x), x @ W0.T + b0), "inactive hooks must be the identity"


def test_eval_mode_and_row_check(setup):
    net, pert, runs, D1, (S, N, M, T) = setup
    L0 = net.layers[0]
    W0, b0 = L0.weight.detach().clone(), L0.bias.detach().clone()
    xe = torch.randn(S * 5, 1, 8)
    pert.n_rows, pert.use_delta = S * 5, True
    ye = L0(xe)
    pert.use_delta = False
    assert torch.allclose(ye[5:10], xe[5:10] @ (W0 + D1.T).T + b0, atol=1e-5)
    assert torch.allclose(ye[:5], xe[:5] @ W0.T + b0, atol=1e-5)
    pert.n_rows, pert.use_delta = 7, True
    with pytest.raises(RuntimeError):
        L0(xe)
    pert.use_delta = False


def test_update_closed_form(setup):
    net, pert, runs, D1, (S, N, M, T) = setup
    P = N // 2
    z, lr, s, rs = np.array([1.0, -0.5, 0.3, 0.8]), 0.7, 1, 3
    sc = runs[s]["sigma"] / math.sqrt(rs)
    exp_U, sq = [], 0.0
    for li in range(2):
        A, B = pert.A[li][s * P:(s + 1) * P, :, :rs], pert.B[li][s * P:(s + 1) * P, :, :rs] / sc
        U = lr / (N * math.sqrt(rs)) * sum((z[2 * p] - z[2 * p + 1]) * A[p] @ B[p].T for p in range(P))
        exp_U.append(U)
        sq += float(U.pow(2).sum())
    before = [pert.D[li].clone() for li in range(2)]
    rms = pert.update(s, z, lr)
    assert torch.allclose(pert.D[0][1], before[0][1] + exp_U[0].T, atol=1e-6)
    assert torch.allclose(pert.D[1][1], before[1][1] + exp_U[1].T, atol=1e-6)
    assert torch.equal(pert.D[0][0], before[0][0]) and torch.equal(pert.D[0][2], before[0][2]), "other runs untouched"
    assert abs(rms - math.sqrt(sq / pert.n_params)) < 1e-7
    saved = pert.get_delta(1)
    pert.set_delta(1, None)
    assert pert.drift(1) == 0
    pert.set_delta(1, saved)
    assert torch.allclose(pert.D[0][1], before[0][1] + exp_U[0].T, atol=1e-6)


def test_half_precision_accumulation():
    """Updates accumulated directly in float16 match float32 accumulation (steps and total have similar size)."""
    g = torch.Generator().manual_seed(0)
    d16, d32 = torch.zeros(4096, dtype=torch.float16), torch.zeros(4096)
    for _ in range(40):
        u = torch.randn(4096, generator=g) * 9e-5
        d16 = (d16.float() + u).half()
        d32 += u
    assert float((d16.float() - d32).norm() / d32.norm()) < 2e-3
