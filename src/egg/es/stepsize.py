import math

import torch


class TwoPointAdaptation:
    """Two-point step-size adaptation (TPA, Hansen 2008) of the learning rate. The last `members` population slots are
    spent on a probe pair at mean +/- the direction of the previous update, rescaled to the norm of an ordinary
    perturbation. If the forward probe outranks the backward one, the last step stopped short along its own direction
    and lr grows; if it ranks lower the step overshot and lr shrinks. The signal is a 1-D fitness comparison, so
    unlike path-length rules (CSA) it does not weaken as the parameter count grows.
    Probes only steer lr: they are left out of the fitness shaping and the parameter update."""

    members = 2

    def __init__(self, update, sigma, rank, scale=1.0, smoothing=0.3, damping=16.0, max_factor=10.0):
        self.update, self.sigma, self.rank, self.scale = update, sigma, rank, scale
        self.smoothing, self.damping = smoothing, damping
        self.lr_min, self.lr_max = update.lr / max_factor, update.lr * max_factor
        self.direction, self.signal = None, 0.0

    def probes(self, layers):
        """{layer: (A [2, out, K], B [2, in, K])}; probe p's weight offset is A_p B_p^T. Zero while there is no
        previous update to probe along, so both slots then evaluate the unperturbed mean."""
        if self.direction is None:
            return {l: (l.weight.new_zeros(2, l.out_features, 1), l.weight.new_zeros(2, l.in_features, 1)) for l in layers}
        return self.direction

    def adapt(self, rewards):
        """rewards: [N, M] with the (forward, backward) probes last. Judges the previous step, so call before update."""
        if self.direction is None:
            return
        f = rewards.mean(1)
        rank = lambda x: (f < x).sum() + 0.5 * (f == x).sum()  # ties share the average rank
        s = ((rank(f[-2]) - rank(f[-1])) / (len(f) - 1)).item()  # in [-1, 1]
        self.signal = (1 - self.smoothing) * self.signal + self.smoothing * s
        self.update.lr = min(max(self.update.lr * math.exp(self.signal / self.damping), self.lr_min), self.lr_max)

    @torch.no_grad()
    def observe(self, noise, weights):
        """Remembers the direction of the update just applied, sum_i f_i A_i B_i^T, as probe factors. Antithetic pairs
        share factors, so this is a sum over pairs of (f_i - f_{i+N/2}) A_i B_i^T; pairs with equal fitness drop out."""
        half = len(weights) // 2
        d = (weights[:half] - weights[half:]).float()
        keep = d != 0
        if not keep.any():
            self.direction = None
            return
        # A pair term has squared norm ~ R * out * in and a perturbation ~ sigma^2 * out * in (terms near-orthogonal).
        coef = self.scale * self.sigma * d[keep] / (self.rank * d.square().sum()).sqrt()
        self.direction = {}
        for layer, (A, B) in noise.items():
            k = keep.to(A.device)
            PA = (A[:half][k] * coef.to(A.device, A.dtype)[:, None, None]).transpose(0, 1).flatten(1)
            PB = B[:half][k].transpose(0, 1).flatten(1)
            self.direction[layer] = torch.stack([PA, -PA]), PB.expand(2, -1, -1)

    def stats(self):
        return {"lr": self.update.lr, "tpa_signal": self.signal}
