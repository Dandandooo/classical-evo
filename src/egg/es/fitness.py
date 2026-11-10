import torch


class ZScoreFitness:
    """Turns rewards [N, M] (member x prompt) into per-member update weights [N]: mean over prompts, then standardise.
    Keeping the per-prompt matrix lets other shapers (e.g. lexicase selection) look at individual cases."""

    def __call__(self, rewards):
        f = rewards.mean(1)
        return (f - f.mean()) / (f.std() + 1e-8)


class PairFitness:
    """Weights from antithetic pair gaps d_j = f_j - f_{j+N/2} on a scale shared across generations: +-d_j / (sqrt(2) s),
    s being a running RMS of the gaps. Standardising inside each generation instead (ZScoreFitness) makes every step
    the same size, so a generation where one member flipped one prompt moves the weights as far as one where half the
    population disagreed; here a step is as large as its generation's evidence. With i.i.d. members the two agree."""

    def __init__(self, decay=0.9):
        self.decay, self.mean_sq, self.steps = decay, 0.0, 0

    def __call__(self, rewards):
        f = rewards.float().mean(1)
        h = len(f) // 2
        d = f[:h] - f[h:]
        self.steps += 1
        self.mean_sq = self.decay * self.mean_sq + (1 - self.decay) * d.square().mean().item()
        scale = (self.mean_sq / (1 - self.decay**self.steps)) ** 0.5  # bias-corrected, as in Adam
        w = d / (2**0.5 * scale) if scale > 0 else torch.zeros_like(d)
        return torch.cat([w, -w])


FITNESS = {"zscore": ZScoreFitness, "pair": PairFitness}
