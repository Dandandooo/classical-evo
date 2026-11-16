import unittest

import torch

from egg.es import AgreementFitness, PairFitness


def population(true_sd, noise_sd, pairs=16, prompts=8, seed=0):
    """Rewards [2 * pairs, prompts] whose pair gaps are a per-pair effect plus per-prompt noise."""
    g = torch.Generator().manual_seed(seed)
    gap = true_sd * torch.randn(pairs, 1, generator=g) + noise_sd * torch.randn(pairs, prompts, generator=g)
    return torch.cat([gap / 2, -gap / 2])


class AgreementFitnessTest(unittest.TestCase):
    def reliability(self, true_sd, noise_sd, steps=400):
        fit = AgreementFitness()
        for s in range(steps):
            fit(population(true_sd, noise_sd, seed=s))
        return fit.reliability

    def test_reliability_is_the_reproducible_share_of_gap_variance(self):
        self.assertLess(self.reliability(0.0, 1.0), 0.1)  # gaps are all prompt noise
        self.assertGreater(self.reliability(1.0, 0.0), 0.99)  # gaps are all direction
        self.assertAlmostEqual(self.reliability(1.0, 8**0.5), 0.5, delta=0.1)  # var(t) = 1, var(e) / M = 1

    def test_weights_are_pair_weights_times_reliability(self):
        fit, pair = AgreementFitness(), PairFitness(decay=0.95)
        for s in range(50):
            rewards = population(1.0, 1.0, seed=s)
            w, p = fit(rewards), pair(rewards)
        torch.testing.assert_close(w, fit.reliability * p)
        torch.testing.assert_close(w[:16], -w[16:])

    def test_noise_only_takes_small_steps(self):
        fit = AgreementFitness()
        sizes = [fit(population(0.0, 1.0, seed=s)).abs().mean().item() for s in range(200)]
        self.assertLess(sum(sizes[100:]) / 100, 0.1)  # PairFitness would average about 0.56

    def test_ramps_up_instead_of_trusting_the_first_generation(self):
        fit = AgreementFitness()
        fit(population(1.0, 0.0))
        self.assertLess(fit.reliability, 0.1)

    def test_all_tied(self):
        fit = AgreementFitness()
        self.assertEqual(fit(torch.ones(8, 4)).abs().max().item(), 0)
        self.assertEqual(fit.stats(), {"reliability": 0.0})


if __name__ == "__main__":
    unittest.main()
