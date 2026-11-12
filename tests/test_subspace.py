import unittest

import torch

from egg import EggrollConfig
from egg.es import EggrollES, LowRankNoise, SGDUpdate, SubspaceNoise, SubspaceUpdate

N, OUT, IN, R = 8, 6, 5, 2


def layer():
    torch.manual_seed(0)
    return torch.nn.Linear(IN, OUT, bias=False)


class SubspaceNoiseTest(unittest.TestCase):
    def test_contract_and_persistence(self):
        l, noise = layer(), SubspaceNoise(N, R, dtype=torch.float32)
        A, B = noise.sample(l)
        self.assertEqual((A.shape, B.shape), ((N, OUT, R), (N, IN, R)))
        torch.testing.assert_close(A[:N // 2], -A[N // 2:])
        U, V = noise.basis[l]
        torch.testing.assert_close(A[:N // 2], U @ noise.core[l])
        A2, B2 = noise.sample(l)
        torch.testing.assert_close(B2, B)  # same bases next generation
        self.assertFalse(torch.equal(A2, A))  # fresh cores
        self.assertEqual(noise.version[l], 0)

    def test_refresh_redraws_bases(self):
        l, noise = layer(), SubspaceNoise(N, R, dtype=torch.float32, refresh=2)
        B = [noise.sample(l)[1][0].clone() for _ in range(5)]
        torch.testing.assert_close(B[0], B[1])
        self.assertFalse(torch.equal(B[1], B[2]))
        torch.testing.assert_close(B[2], B[3])
        self.assertFalse(torch.equal(B[3], B[4]))
        self.assertEqual(noise.version[l], 2)

    def test_perturbation_entries_have_unit_scale(self):
        """sigma / sqrt(r) * U C V^T has entry std sigma, like LowRankNoise's sigma / sqrt(R) * A B^T."""
        l = torch.nn.Linear(64, 64, bias=False)
        for noise in (SubspaceNoise(512, 4, dtype=torch.float32), LowRankNoise(512, 4, dtype=torch.float32)):
            A, B = noise.sample(l)
            E = torch.einsum("nor,nir->noi", A, B) / 4**0.5
            self.assertAlmostEqual(E.std().item(), 1, delta=0.15)


class SubspaceUpdateTest(unittest.TestCase):
    def test_sgd_is_the_plain_update_on_the_same_factors(self):
        f = torch.randn(N)
        steps = []
        for make in (lambda n: SubspaceUpdate(1e-2, n, "sgd"), lambda n: SGDUpdate(1e-2, R)):
            l, noise = layer(), SubspaceNoise(N, R, dtype=torch.float32)
            before = l.weight.detach().clone()
            make(noise)({l: noise.sample(l)}, f)
            steps.append(l.weight.detach() - before)
        torch.testing.assert_close(*steps)

    def test_adam_step_stays_in_subspace_and_has_lr_scale(self):
        l, noise = layer(), SubspaceNoise(N, R, dtype=torch.float32)
        before = l.weight.detach().clone()
        SubspaceUpdate(1e-2, noise)({l: noise.sample(l)}, torch.randn(N))
        step = l.weight.detach() - before
        U, V = noise.basis[l]
        D = torch.linalg.pinv(U) @ step @ torch.linalg.pinv(V.T)
        torch.testing.assert_close(U @ D @ V.T, step, atol=1e-6, rtol=1e-4)
        torch.testing.assert_close(D.abs(), torch.full((R, R), 1e-2 / R**0.5), rtol=1e-3, atol=0)  # first adam step is a sign

    def test_state_resets_when_bases_are_redrawn(self):
        l, noise = layer(), SubspaceNoise(N, R, dtype=torch.float32, refresh=2)
        update = SubspaceUpdate(1e-2, noise)
        for expected in (1, 2, 1, 2, 1):
            update({l: noise.sample(l)}, torch.randn(N))
            self.assertEqual(update.state[l][1], expected)


class ToyProblemTest(unittest.TestCase):
    """ES on a real forward pass: reward is minus the squared error of the perturbed layer against a target that
    differs from the layer inside its subspace, so the subspace search can reach it."""

    def run_es(self, **overrides):
        torch.manual_seed(0)
        l = torch.nn.Linear(16, 16, bias=False)
        config = EggrollConfig(**{"population": 16, "sigma": 1e-2, "lr": 3e-3, "subspace": 2, **overrides})
        es = EggrollES.from_config(None, config, layers=[l])
        es.noise.dtype = torch.float32
        es.perturb()  # draws the bases
        U, V = es.noise.basis[l]
        target = l.weight.detach() + 0.1 * U @ torch.randn(2, 2) @ V.T
        es.step(torch.zeros(16, 1))
        x = torch.randn(64, 16)
        y = x @ target.T
        loss = lambda: (l(x) - y).square().mean().item()
        start = loss()
        for _ in range(300):
            es.perturb()
            out = l(x.repeat(16, 1)).view(16, 64, 16)
            es.step(-(out - y).square().mean(2))
        return loss() / start

    def test_adam_descends(self):
        self.assertLess(self.run_es(), 0.1)

    def test_sgd_descends(self):
        self.assertLess(self.run_es(subspace_optimizer="sgd", lr=3e-2), 0.5)


if __name__ == "__main__":
    unittest.main()
