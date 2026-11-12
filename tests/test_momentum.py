import unittest

import torch

from egg import EggrollConfig
from egg.es import EggrollES, MutationMomentum

N, K, OUT, IN, R = 8, 2, 5, 3, 1
H = N // 2


def fresh(layer, seed):
    """An antithetic population of N - 2K fresh members, as LowRankNoise would sample it."""
    g = torch.Generator().manual_seed(seed)
    A, B = torch.randn(H - K, OUT, R, generator=g), torch.randn(H - K, IN, R, generator=g)
    return torch.cat([A, -A]), torch.cat([B, B])


def pair_weights(d):
    """Member weights whose pair gaps w_j - w_{j+H} are d."""
    d = torch.tensor(d, dtype=torch.float32)
    return torch.cat([d / 2, -d / 2])


class MutationMomentumTest(unittest.TestCase):
    def setUp(self):
        self.layer = object()

    def generation(self, m, seed):
        return {self.layer: m.extend(self.layer, *fresh(self.layer, seed))}

    def test_layout_before_first_observe(self):
        m = MutationMomentum(K, 0.5)
        (A, B), = self.generation(m, 0).values()
        fA, fB = fresh(self.layer, 0)
        self.assertEqual(A.shape, (N, OUT, R))
        torch.testing.assert_close(A[:H - K], fA[:H - K])
        torch.testing.assert_close(A[H:N - K], fA[H - K:])
        self.assertTrue((A[H - K:H] == 0).all() and (A[N - K:] == 0).all())
        torch.testing.assert_close(A[:H], -A[H:])
        torch.testing.assert_close(B[:H], B[H:])

    # pairs 0 .. H-K-1 are fresh, pairs H-K .. H-1 are the kept slots

    def test_keeps_strongest_pairs_oriented_and_scaled(self):
        m = MutationMomentum(K, 0.5)
        noise = self.generation(m, 0)
        A0, B0 = noise[self.layer]
        m.observe(noise, pair_weights([-3.0, 2.0, 0.0, 0.0]))  # pair 0 (- won) then pair 1 (+ won)
        A1, B1 = self.generation(m, 1)[self.layer]
        torch.testing.assert_close(A1[H - K:H], torch.stack([-A0[0] * 2.5, A0[1] * 2.0]))
        torch.testing.assert_close(B1[H - K:H], torch.stack([B0[0], B0[1]]))
        torch.testing.assert_close(A1[N - K:], -A1[H - K:H])

    def test_gain_restarts_without_compound(self):
        m = MutationMomentum(K, 0.5)
        noise = self.generation(m, 0)
        base = noise[self.layer][0][0].clone()
        m.observe(noise, pair_weights([2.0, 1.0, 0.0, 0.0]))
        m.observe(self.generation(m, 1), pair_weights([0.0, 0.0, 2.0, 0.5]))  # kept slot 0 wins again by 2
        A = self.generation(m, 2)[self.layer][0]
        torch.testing.assert_close(A[H - K], base * 2.0)  # 1 + 0.5 * 2, not 2 * 2

    def test_compound_grows_caps_and_resets(self):
        m = MutationMomentum(K, 0.5, compound=True, max_gain=3.0)
        noise = self.generation(m, 0)
        base = noise[self.layer][0][0].clone()
        m.observe(noise, pair_weights([2.0, 1.0, 0.0, 0.0]))
        self.assertAlmostEqual(m.gain[0].item(), 2.0)
        m.observe(self.generation(m, 1), pair_weights([0.0, 0.0, 1.0, 0.5]))  # + wins again by 1: 2 * 1.5
        self.assertAlmostEqual(m.gain[0].item(), 3.0)
        noise = self.generation(m, 2)
        torch.testing.assert_close(noise[self.layer][0][H - K], base * 3.0)
        m.observe(noise, pair_weights([0.0, 0.0, 2.0, 0.5]))
        self.assertAlmostEqual(m.gain[0].item(), 3.0)  # 3 * 2 capped at 3
        m.observe(self.generation(m, 3), pair_weights([0.0, 0.0, -2.0, 0.5]))  # - won: reoriented, gain restarts
        self.assertAlmostEqual(m.gain[0].item(), 2.0)
        torch.testing.assert_close(self.generation(m, 4)[self.layer][0][H - K], -base * 2.0)

    def test_new_pair_starts_fresh_gain_under_compound(self):
        m = MutationMomentum(K, 0.5, compound=True)
        m.observe(self.generation(m, 0), pair_weights([2.0, 1.0, 0.0, 0.0]))
        m.observe(self.generation(m, 1), pair_weights([3.0, 0.0, 0.0, 1.0]))  # fresh pair 0 and kept slot 1 win
        torch.testing.assert_close(m.gain, torch.tensor([2.5, 1.5 * 1.5]))


    def test_update_only_gain(self):
        m = MutationMomentum(K, 0.5, compound=True, scale_eval=False)
        noise = self.generation(m, 0)
        base = noise[self.layer][0][0].clone()
        w = pair_weights([2.0, 1.0, 0.0, 0.0])
        torch.testing.assert_close(m.weigh(w), w)  # nothing kept yet
        m.observe(noise, w)
        noise = self.generation(m, 1)
        torch.testing.assert_close(noise[self.layer][0][H - K], base)  # re-tested at plain sigma
        w = pair_weights([0.0, 0.0, 2.0, 0.5])
        torch.testing.assert_close(m.weigh(w), w * torch.tensor([1, 1, 2, 1.5] * 2))
        m.observe(noise, w)  # slot 0 wins again: gain compounds to 2 * 2, base is not rescaled
        self.assertAlmostEqual(m.gain[0].item(), 4.0)
        torch.testing.assert_close(self.generation(m, 2)[self.layer][0][H - K], base)


class RetestStatsTest(MutationMomentumTest):
    def test_reports_how_kept_pairs_did_again(self):
        m = MutationMomentum(K, 0.0)
        self.assertEqual(m.observe(self.generation(m, 0), pair_weights([-3.0, 2.0, 0.0, 0.0])), {})
        stats = m.observe(self.generation(m, 1), pair_weights([0.0, 0.0, 1.0, -0.5]))  # one wins again, one flips
        self.assertAlmostEqual(stats["selected_gap"], 2.5)
        self.assertAlmostEqual(stats["retest_gap"], 0.25)
        self.assertAlmostEqual(stats["retest_win"], 0.5)


class EggrollCarryTest(unittest.TestCase):
    def test_step_keeps_population_size(self):
        torch.manual_seed(0)
        model = torch.nn.Sequential(torch.nn.Linear(IN, OUT), torch.nn.Linear(OUT, 2))
        es = EggrollES.from_config(model, EggrollConfig(population=N, carry=K, carry_gain=0.5, carry_compound=True))
        before = [l.weight.clone() for l in es.layers]
        for _ in range(3):
            es.perturb()
            self.assertTrue(all(len(A) == N for A, _ in es.current.values()))
            es.step(torch.rand(N, 4))
        self.assertTrue(all((l.weight != w).any() for l, w in zip(es.layers, before)))
        es.perturbation.remove()


if __name__ == "__main__":
    unittest.main()
