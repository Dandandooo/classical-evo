from abc import ABC, abstractmethod

import torch


class NoiseGenerator(ABC):
    """Generic sampling interface for noise generation.
    Contract: sample(layer) -> A [N, out, R], B [N, in, R], member i's perturbation being A_i B_i^T;
    consumed by LowRankPerturbation and SGDUpdate.
    Antithetic: members i and i + N/2 share B and get +A and -A, i.e. +E and -E, so draw() must be sign-symmetric.
    Subclasses override draw(); samplers that need more control (orthogonal, guided) override sample()."""

    def __init__(self, population, rank, seed=0, dtype=torch.bfloat16):
        assert population % 2 == 0, "population must be even for antithetic sampling"
        self.population, self.rank, self.seed, self.dtype = population, rank, seed, dtype
        self.generators = {}

    def generator(self, device):
        if device not in self.generators:
            self.generators[device] = torch.Generator(device).manual_seed(self.seed)
        return self.generators[device]

    @abstractmethod
    def draw(self, n, rows, g, device):
        """n factor matrices [n, rows, R]."""

    def sample(self, layer):
        device, half = layer.weight.device, self.population // 2
        g = self.generator(device)
        A = self.draw(half, layer.out_features, g, device)
        B = self.draw(half, layer.in_features, g, device)
        return torch.cat([A, -A]), torch.cat([B, B])


class LowRankNoise(NoiseGenerator):
    """Gaussian factors."""

    def draw(self, n, rows, g, device):
        return torch.randn(n, rows, self.rank, generator=g, device=device, dtype=self.dtype)
