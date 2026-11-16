import torch


class MomentumGuide:
    """Guided ES in the subspace of the last `window` update directions: momentum whose coefficients are measured.
    Each kept generation k leaves one direction D_k = sum_j e_kj A_kj B_kj^T, its update direction with the pair gaps
    normalised (|e_k| = 1) so that D_k is as large as one member's perturbation. Member i is then perturbed by
        sqrt(1 - alpha) A_i B_i^T + sqrt(alpha / K) sum_k c_ik D_k,   c_ik ~ N(0, 1), antithetic like A,
    which has the size of an ordinary perturbation but spends the share alpha of its variance on K directions instead
    of spreading all of it over out * in. The usual update sum_i w_i (perturbation_i) then splits into the fresh part
    and sum_k b_k D_k with b_k = sum_i w_i c_ik: every past generation is re-applied with a coefficient this
    generation measured for it on its own prompts. History momentum fixes that coefficient at beta^age whatever the
    rewards say; here a direction that still pays is pushed again (b_k > 0), one that stopped mattering gets about
    nothing, and one that overshot is taken back (b_k < 0).
    A past update is a much better guess than a fresh direction: it aligns with the true gradient about sqrt(pairs *
    reliability) times as well, so a slot of variance spent on it sees a larger slope.
    Only the fresh part of a generation becomes a direction, so directions stay sums of pair factors:
    window * N / 2 pairs per layer. The coefficients c are shared by all layers, a direction being one move of the
    whole model.
    z_k = b_k / |pair gaps| is standard normal if D_k is worth no more than a random direction; stats() reports the
    newest direction's and the mean over directions."""

    def __init__(self, window, alpha=0.5, seed=0):
        self.window, self.alpha = window, alpha
        self.generator = torch.Generator().manual_seed(seed)
        self.factors = {}  # layer -> (GA [K * pairs, out, R], GB [K * pairs, in, R]), e folded into GA, newest first
        self.count = self.pairs = 0  # K, and pairs per direction
        self.coef = None  # c [N, K] of the current population
        self.z = torch.zeros(0)

    def mix(self):
        """What the fresh factors A are scaled by this generation."""
        return (1 - self.alpha) ** 0.5 if self.count else 1.0

    def spread(self):
        return (self.alpha / self.count) ** 0.5

    def draw(self, population):
        c = torch.randn(population // 2, self.count, generator=self.generator)
        self.coef = torch.cat([c, -c])

    def guides(self):
        """{layer: (PA [out, K pairs R], PB [in, K pairs R], S [N, K pairs R])} for LowRankPerturbation."""
        out = {}
        for layer, (GA, GB) in self.factors.items():
            S = (self.spread() * self.coef).repeat_interleave(self.pairs * GA.shape[-1], dim=1)
            out[layer] = GA.transpose(0, 1).flatten(1), GB.transpose(0, 1).flatten(1), S.to(GA)
        return out

    def step(self, update, noise, weights):
        """Applies the update of a population perturbed as above (noise holding the fresh factors, A already scaled
        by mix()) and takes its fresh part in as the newest direction. Returns the relative sizes of the two parts."""
        n = len(weights)
        h = n // 2
        w = weights.float().cpu()
        step_rel, guide_rel = update(noise, weights), 0.0
        d = w[:h] - w[h:]
        if self.count:
            b = w @ self.coef
            self.z = b / d.norm() if d.norm() > 0 else torch.zeros_like(b)
            # the update divides by the number of weights it is given; the population has n
            f = (self.spread() * b).repeat_interleave(self.pairs) * (self.count * self.pairs / n)
            guide_rel = update(self.factors, f)
            # the gaps also hold what the guided part of each pair earned, which says nothing about its fresh factors:
            # take out a ridge fit of the gaps on c, the penalty being the variance ratio of the two parts when
            # directions are no better than random
            c = self.coef[:h]
            ridge = self.count * (1 - self.alpha) / self.alpha * torch.eye(self.count)
            d = d - c @ torch.linalg.solve(c.T @ c + ridge, c.T @ d)
        if d.norm() > 0:
            e = d / (self.mix() * d.norm())
            keep = (self.window - 1) * h
            for layer, (A, B) in noise.items():
                oldA, oldB = self.factors.get(layer, (A[:0], B[:0]))
                self.factors[layer] = torch.cat([A[:h] * e.to(A).view(-1, 1, 1), oldA[:keep]]), torch.cat([B[:h], oldB[:keep]])
            self.count, self.pairs = min(self.count + 1, self.window), h
        return step_rel, guide_rel

    def stats(self):
        if not len(self.z):
            return {"guide_z": 0.0, "guide_z_mean": 0.0}
        return {"guide_z": self.z[0].item(), "guide_z_mean": self.z.mean().item()}
