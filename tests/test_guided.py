import unittest

import torch

from egg import EggrollConfig
from egg.es import EggrollES, LowRankNoise, LowRankPerturbation, MomentumGuide, SGDUpdate, ZScoreFitness

N, SIGMA, LR, ALPHA = 8, 1e-2, 1e-2, 0.5
H = N // 2


def make(out=5, inp=3, window=3, guide=True, seed=0):
    torch.manual_seed(seed)
    layer = torch.nn.Linear(inp, out, bias=False, dtype=torch.float32)
    es = EggrollES([layer], LowRankNoise(N, 1, seed, dtype=torch.float32), LowRankPerturbation([layer], SIGMA, 1),
                   ZScoreFitness(), SGDUpdate(LR, 1), MomentumGuide(window, ALPHA, seed) if guide else None)
    return layer, es


def rewards(seed):
    return torch.rand(N, 4, generator=torch.Generator().manual_seed(seed))


def directions(guide, layer):
    """D_k [K, out, in] from the kept factors."""
    GA, GB = guide.factors[layer]
    return torch.einsum("kjor,kjir->koi", GA.view(guide.count, guide.pairs, *GA.shape[1:]),
                        GB.view(guide.count, guide.pairs, *GB.shape[1:]))


def members(es, layer):
    """Every member's full perturbation [N, out, in], before sigma."""
    A, B = es.current[layer]
    E = A @ B.transpose(1, 2)
    if es.guide.count:
        E = E + es.guide.spread() * torch.einsum("nk,koi->noi", es.guide.coef, directions(es.guide, layer))
    return E


class MomentumGuideTest(unittest.TestCase):
    def test_first_direction_is_the_normalised_update(self):
        layer, es = make()
        es.perturb()
        A, B = es.current[layer]
        w = ZScoreFitness()(rewards(0))
        es.step(rewards(0))
        G = torch.einsum("n,nor,nir->oi", w, A, B)
        D, = directions(es.guide, layer)
        torch.testing.assert_close(D, G / (w[:H] - w[H:]).norm(), rtol=1e-4, atol=1e-6)

    def test_members_see_fresh_plus_guided_and_update_sums_them(self):
        layer, es = make()
        for s in range(3):
            es.perturb()
            es.step(rewards(s))
        self.assertEqual(es.guide.count, 3)
        es.perturb()
        E = members(es, layer)
        x = torch.randn(N, 2, 3)
        y = layer(x.view(N * 2, 3)).view(N, 2, 5)
        for i in (0, 3, 6):
            torch.testing.assert_close(y[i], x[i] @ (layer.weight + SIGMA * E[i]).T, rtol=1e-4, atol=1e-6)
        torch.testing.assert_close(E[:H], -E[H:])
        before = layer.weight.detach().clone()
        w = ZScoreFitness()(rewards(9))
        stats = es.step(rewards(9))
        torch.testing.assert_close(layer.weight - before, LR / N * torch.einsum("n,noi->oi", w, E), rtol=1e-4, atol=1e-7)
        self.assertGreater(stats["guide_rel"], 0)

    def test_window_and_perturbation_size(self):
        layer, es = make(out=64, inp=64, window=2)
        for s in range(4):
            es.perturb()
            es.step(rewards(s))
        self.assertEqual((es.guide.count, len(es.guide.factors[layer][0])), (2, 2 * H))
        D = directions(es.guide, layer)
        for k in range(2):  # a direction is as large as one member's raw perturbation, sqrt(out * in)
            self.assertAlmostEqual(D[k].norm().item() / 64, 1, delta=0.35)
        es.perturb()
        self.assertAlmostEqual(members(es, layer).norm(dim=(1, 2)).mean().item() / 64, 1, delta=0.2)
        es.perturbation.clear()

    def test_degenerate_generation_leaves_no_direction(self):
        layer, es = make()
        es.perturb()
        stats = es.step(torch.ones(N, 4))
        self.assertEqual((es.guide.count, stats["guide_z"], stats["guide_rel"]), (0, 0.0, 0.0))

    def progress(self, guide, seed, steps=40):
        """Climb of a noise-free linear reward <T, W> over a run."""
        layer, es = make(out=48, inp=48, window=4, guide=guide, seed=seed)
        T = torch.randn(48, 48, generator=torch.Generator().manual_seed(100 + seed))
        x = torch.eye(48).repeat(N, 1)
        start = (layer.weight * T).sum().item()
        for _ in range(steps):
            es.perturb()
            y = layer(x).view(N, 48, 48)  # member i's weights, transposed
            stats = es.step((y * T.T).sum((1, 2)).view(N, 1))
        return (layer.weight * T).sum().item() - start, stats

    def test_past_updates_beat_fresh_directions_on_a_stable_gradient(self):
        plain = sum(self.progress(False, s)[0] for s in range(3))
        runs = [self.progress(True, s) for s in range(3)]
        self.assertGreater(sum(p for p, _ in runs), 1.15 * plain)
        self.assertGreater(sum(s["guide_z_mean"] for _, s in runs) / 3, 0.3)

    def test_from_config(self):
        layer = torch.nn.Linear(3, 5, bias=False, dtype=torch.float32)
        es = EggrollES.from_config(None, EggrollConfig(population=N, guide=3, guide_alpha=0.2), [layer])
        self.assertEqual((es.guide.window, es.guide.alpha), (3, 0.2))
        self.assertIsNone(EggrollES.from_config(None, EggrollConfig(population=N), [layer]).guide)


if __name__ == "__main__":
    unittest.main()
