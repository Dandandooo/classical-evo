import unittest

import torch

from egg.es import EggrollES, LowRankNoise, LowRankPerturbation, SGDUpdate, ZScoreFitness
from egg.es.diagnostics import signal_stats


class SignalStatsTest(unittest.TestCase):
    def test_all_tied(self):
        rewards = torch.ones(8, 4)
        s = signal_stats(rewards, ZScoreFitness()(rewards))
        self.assertEqual((s["flipped"], s["tied"], s["pairs_split"], s["fit_std"], s["weight_max"]), (0, 1, 0, 0, 0))

    def test_single_flip_drives_the_step(self):
        rewards = torch.ones(8, 4)
        rewards[5, 2] = 0  # member 5, the antithetic partner of member 1, breaks one prompt
        s = signal_stats(rewards, ZScoreFitness()(rewards))
        self.assertAlmostEqual(s["flipped"], 1 / 32)
        self.assertAlmostEqual(s["tied"], 7 / 8)
        self.assertAlmostEqual(s["pairs_split"], 1 / 4)
        self.assertAlmostEqual(s["weight_max"], 7 / 8**0.5, places=4)  # one outlier among N has |z| = (N - 1) / sqrt(N)


class StepTest(unittest.TestCase):
    def test_step_reports_stats_and_relative_size(self):
        layer = torch.nn.Linear(3, 5, bias=False, dtype=torch.float32)
        before = layer.weight.detach().clone()
        es = EggrollES([layer], LowRankNoise(8, 1, dtype=torch.float32), LowRankPerturbation([layer], 1e-3, 1),
                       ZScoreFitness(), SGDUpdate(1e-2, 1))
        es.perturb()
        rewards = torch.ones(8, 4)
        rewards[5, 2] = 0
        stats = es.step(rewards)
        self.assertAlmostEqual(stats["step_rel"], ((layer.weight - before).norm() / before.norm()).item(), places=5)
        self.assertGreater(stats["step_rel"], 0)
        self.assertEqual(stats["pairs_split"], 0.25)


if __name__ == "__main__":
    unittest.main()
