import unittest

import torch

from egg.es import PairFitness, SGDUpdate, ZScoreFitness


class PairFitnessTest(unittest.TestCase):
    def test_antisymmetric_and_matches_zscore_scale(self):
        torch.manual_seed(0)
        rewards = torch.rand(4096, 4)
        w, z = PairFitness()(rewards), ZScoreFitness()(rewards)
        torch.testing.assert_close(w[:2048], -w[2048:])
        self.assertAlmostEqual((w[:2048] - w[2048:]).std().item() / (z[:2048] - z[2048:]).std().item(), 1, places=1)

    def test_step_scales_with_evidence(self):
        fit = PairFitness()
        busy = torch.ones(8, 4)
        busy[:2] = 0  # two pairs split by a full point
        fit(busy)
        quiet = torch.ones(8, 4)
        quiet[5, 2] = 0  # one pair split by a quarter point
        w = fit(quiet)
        self.assertLess(w.abs().max().item(), 0.5)  # z-scoring would give 7 / sqrt(8) = 2.47
        self.assertEqual(fit(torch.ones(8, 4)).abs().max().item(), 0)

    def test_all_tied_from_the_start(self):
        self.assertEqual(PairFitness()(torch.ones(8, 4)).abs().max().item(), 0)


class CompensatedUpdateTest(unittest.TestCase):
    def run_steps(self, compensate, steps=200):
        torch.manual_seed(0)
        layer = torch.nn.Linear(64, 64, bias=False)
        layer = layer.to(torch.bfloat16)
        start = layer.weight.detach().float().clone()
        total = torch.zeros_like(start)  # the exact sum of steps
        update = SGDUpdate(1e-4, 1, compensate)
        for _ in range(steps):
            A, B, f = torch.randn(8, 64, 1), torch.randn(8, 64, 1), torch.randn(8)
            total += 1e-4 / 8 * torch.einsum("n,nor,nir->oi", f, A, B)
            update({layer: (A, B)}, f)
        return ((layer.weight.float() - start - total).norm() / total.norm()).item()

    def test_tracks_exact_sum_in_half_precision(self):
        """Error of the weights' total movement relative to the exact sum of steps."""
        plain, compensated = self.run_steps(False), self.run_steps(True)
        self.assertLess(compensated, 0.5)
        self.assertGreater(plain, 2 * compensated)


if __name__ == "__main__":
    unittest.main()
