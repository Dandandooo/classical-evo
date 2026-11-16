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


class AgreementFitness:
    """PairFitness weights shrunk by how far a pair's gap can be trusted on prompts it was not measured on.
    A pair's gap on prompt p is g_jp = r_jp - r_{j+N/2,p} = t_j + e_jp: t_j is what the direction does to the reward in
    general and e_jp what it does to this prompt in particular. Two different prompts share only t_j, so
    mean_{p != q} g_jp g_jq estimates t_j^2 without bias, while the squared mean gap d_j^2 that every other shaper
    acts on estimates t_j^2 + var(e) / M. Their ratio over pairs and generations (running means, rate 1 - decay),
        reliability = E[t^2] / E[d^2],
    is the share of the gaps' variance that would come back on fresh prompts, and reliability * d_j is the best linear
    guess of t_j. So weights are reliability * d_j / (sqrt(2) s): a step is as long as its evidence is reproducible,
    and when one generation's gaps say nothing about the next batch (reliability 0) the weights stay where they are
    rather than taking a full-size step along noise. lr is then the step for fully reproducible evidence.
    Needs M >= 2. The cross term's running mean is not bias-corrected, so reliability ramps up from 0 over the first
    1 / (1 - decay) generations instead of trusting the first few estimates."""

    def __init__(self, decay=0.95):
        self.decay, self.cross, self.mean_sq, self.steps, self.reliability = decay, 0.0, 0.0, 0, 0.0

    def __call__(self, rewards):
        r = rewards.float()
        h, M = len(r) // 2, r.shape[1]
        assert M >= 2, "agreement fitness compares prompts with each other, so it needs prompts_per_step >= 2"
        g = r[:h] - r[h:]
        d = g.mean(1)
        cross = ((g.sum(1).square() - g.square().sum(1)) / (M * (M - 1))).mean().item()
        self.steps += 1
        self.cross = self.decay * self.cross + (1 - self.decay) * cross
        self.mean_sq = self.decay * self.mean_sq + (1 - self.decay) * d.square().mean().item()
        if self.mean_sq == 0:
            self.reliability = 0.0
            return torch.zeros(2 * h)
        mean_sq = self.mean_sq / (1 - self.decay**self.steps)  # bias-corrected, as in Adam
        self.reliability = min(max(self.cross / mean_sq, 0.0), 1.0)
        w = self.reliability * d / (2 * mean_sq) ** 0.5
        return torch.cat([w, -w])

    def stats(self):
        return {"reliability": self.reliability}


FITNESS = {"zscore": ZScoreFitness, "pair": PairFitness, "agree": AgreementFitness}
