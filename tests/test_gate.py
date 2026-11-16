import unittest

import torch

from egg import EggrollConfig
from egg.es import EggrollES, LowRankNoise, LowRankPerturbation, SGDUpdate, VelocityGate, ZScoreFitness

N, OUT, IN, SIGMA, LR = 8, 5, 3, 1e-2, 1e-2
n = N - 2
h = n // 2


def make(window=4, beta=0.5, **kw):
    torch.manual_seed(0)
    layer = torch.nn.Linear(IN, OUT, bias=False, dtype=torch.float32)
    update = SGDUpdate(LR, 1)
    gate = VelocityGate(update, SIGMA, 1, window, beta, **kw)
    es = EggrollES([layer], LowRankNoise(n, 1, dtype=torch.float32), LowRankPerturbation([layer], SIGMA, 1, 2),
                   ZScoreFitness(), update, gate)
    return layer, es, gate


def rewards(seed, probe):
    """[N, 4] with random member rewards and the probe pair's set to (forward, backward)."""
    r = torch.rand(N, 4, generator=torch.Generator().manual_seed(seed))
    r[n], r[n + 1] = probe
    return r


def direction(noise, weights):
    """G, the update direction of a generation: 1 / n * sum_i w_i A_i B_i^T."""
    (A, B), = noise.values()
    return torch.einsum("n,nor,nir->oi", weights, A, B) / n


class VelocityGateTest(unittest.TestCase):
    def run_steps(self, es, layer, probe, steps=4):
        """Runs generations and returns their update directions, oldest first."""
        G = []
        for s in range(steps):
            es.perturb()
            r = rewards(s, probe)
            G.append(direction(es.current, ZScoreFitness()(r[:n])))
            es.step(r)
        return G

    def test_winning_probe_gives_heavy_ball(self):
        layer, es, gate = make(rate=1.0, gain=1e9)
        start = layer.weight.detach().clone()
        G = self.run_steps(es, layer, (1.0, 0.0))
        self.assertEqual(gate.gamma, 1.0)
        b = gate.beta
        total = G[0] + (G[1] + b * G[0]) + (G[2] + b * G[1] + b**2 * G[0]) + (G[3] + b * G[2] + b**2 * G[1] + b**3 * G[0])
        torch.testing.assert_close(layer.weight - start, LR * total, rtol=1e-4, atol=1e-7)

    def test_window_drops_old_generations(self):
        layer, es, gate = make(window=2, rate=1.0, gain=1e9)
        start = layer.weight.detach().clone()
        G = self.run_steps(es, layer, (1.0, 0.0))
        b = gate.beta
        total = G[0] + (G[1] + b * G[0]) + (G[2] + b * G[1] + b**2 * G[0]) + (G[3] + b * G[2] + b**2 * G[1])
        torch.testing.assert_close(layer.weight - start, LR * total, rtol=1e-4, atol=1e-7)
        self.assertEqual(len(gate.factors[layer][0]), 2 * h)

    def test_losing_probe_adds_nothing_with_floor_zero(self):
        layer, es, gate = make(floor=0.0)
        start = layer.weight.detach().clone()
        G = self.run_steps(es, layer, (0.0, 1.0))
        self.assertLess(gate.trust, 0)
        self.assertEqual(gate.gamma, 0.0)
        torch.testing.assert_close(layer.weight - start, LR * sum(G), rtol=1e-4, atol=1e-7)

    def test_losing_probe_takes_steps_back(self):
        layer, es, gate = make(rate=1.0, gain=1e9)
        start = layer.weight.detach().clone()
        G = self.run_steps(es, layer, (0.0, 1.0), steps=2)
        self.assertEqual(gate.gamma, -1.0)
        torch.testing.assert_close(layer.weight - start, LR * (G[0] + G[1] - gate.beta * G[0]), rtol=1e-4, atol=1e-7)

    def test_trust_is_a_running_mean_in_units_of_ordinary_gaps(self):
        layer, es, gate = make(rate=0.25)
        self.run_steps(es, layer, (0.5, 0.5), steps=3)
        self.assertEqual((gate.trust, gate.gamma), (0.0, 0.0))  # a tied probe says nothing
        es.perturb()
        r = rewards(9, (1.0, 0.0))
        es.step(r)
        self.assertGreater(gate.gap, 1)  # a full-point gap is larger than the members' typical one
        self.assertAlmostEqual(gate.trust, 0.25 * gate.gap, places=6)

    def test_probes_see_the_velocity_at_perturbation_size(self):
        layer, es, gate = make()
        self.run_steps(es, layer, (1.0, 0.0), steps=3)
        es.perturb()
        (A, B), = es.current.values()
        (FA, FB), = gate.factors.values()
        c = gate.coefficients()
        V = torch.einsum("k,kor,kir->oi", c, FA, FB)
        P = SIGMA * V / c.norm()
        x = torch.randn(N, 2, IN)
        y = layer(x.view(N * 2, IN)).view(N, 2, OUT)
        W = layer.weight
        torch.testing.assert_close(y[n], x[n] @ (W + P).T, rtol=1e-4, atol=1e-6)
        torch.testing.assert_close(y[n + 1], x[n + 1] @ (W - P).T, rtol=1e-4, atol=1e-6)
        torch.testing.assert_close(y[1], x[1] @ (W + SIGMA * A[1] @ B[1].T).T, rtol=1e-4, atol=1e-6)
        es.perturbation.clear()

    def test_probe_slots_are_unperturbed_before_any_velocity(self):
        layer, es, gate = make()
        es.perturb()
        x = torch.randn(N, 2, IN)
        y = layer(x.view(N * 2, IN)).view(N, 2, OUT)
        torch.testing.assert_close(y[n:], x[n:] @ layer.weight.T)
        stats = es.step(rewards(0, (1.0, 0.0)))
        self.assertEqual((stats["vel_gamma"], stats["vel_rel"]), (0.0, 0.0))

    def test_from_config(self):
        layer = torch.nn.Linear(IN, OUT, bias=False, dtype=torch.float32)
        es = EggrollES.from_config(None, EggrollConfig(population=N, gate=3), [layer])
        self.assertEqual((es.noise.population, es.perturbation.extra, es.gate.window), (n, 2, 3))
        self.assertIsNone(EggrollES.from_config(None, EggrollConfig(population=N), [layer]).gate)


if __name__ == "__main__":
    unittest.main()
