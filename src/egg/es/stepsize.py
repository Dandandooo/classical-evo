import math

import torch


class TwoPointAdaptation:
    """Two-point step-size adaptation (TPA, Hansen 2008) of the learning rate, ported from
    claude/momentum-mean-shift-bias-8cd67b to the gate interface so it runs in the same setup as VelocityGate.
    The last `members` population slots are a probe pair at mean +/- the direction of the previous update, rescaled to
    the norm of an ordinary perturbation. If the forward probe outranks the backward one, the last step stopped short
    along its own direction and lr grows; if it ranks lower the step overshot and lr shrinks:
        signal <- (1 - smoothing) signal + smoothing * (rank(forward) - rank(backward)) / (N - 1)
        lr <- clamp(lr * exp(signal / damping), lr0 / max_factor, lr0 * max_factor)
    Probes only steer lr: they are left out of the fitness shaping and the parameter update. Unlike VelocityGate,
    which can only add or take back past steps, this scales every step from now on, the current one included."""

    members = 2

    def __init__(self, update, sigma, rank, scale=1.0, smoothing=0.3, damping=16.0, max_factor=10.0):
        self.update, self.sigma, self.rank, self.scale = update, sigma, rank, scale
        self.smoothing, self.damping = smoothing, damping
        self.lr_min, self.lr_max = update.lr / max_factor, update.lr * max_factor
        self.direction, self.signal = {}, 0.0

    def probes(self):
        """{layer: (PA [out, K], PB [in, K], signs [2])}, the probe pair seeing W +/- PA PB^T; {} before the first
        update, so both probes then evaluate the unperturbed mean."""
        return self.direction

    def adapt(self, rewards):
        """rewards: [N, M] with the (forward, backward) probes last. Judges the previous step, so call before step()."""
        if not self.direction:
            return
        f = rewards.float().mean(1)
        rank = lambda x: (f < x).sum() + 0.5 * (f == x).sum()  # ties share the average rank
        s = ((rank(f[-2]) - rank(f[-1])) / (len(f) - 1)).item()  # in [-1, 1]
        self.signal = (1 - self.smoothing) * self.signal + self.smoothing * s
        self.update.lr = min(max(self.update.lr * math.exp(self.signal / self.damping), self.lr_min), self.lr_max)

    @torch.no_grad()
    def step(self, noise, weights):
        """Applies the update at the current lr, then remembers its direction, sum_j (w_j - w_{j+N/2}) A_j B_j^T, as
        the next probe. Returns (relative step size, 0) to match VelocityGate.step."""
        step_rel = self.update(noise, weights)
        half = len(weights) // 2
        d = (weights[:half] - weights[half:]).float()
        keep = d != 0
        self.direction = {}
        if keep.any():
            # A pair term has squared norm ~ R * out * in and a perturbation ~ sigma^2 * out * in (terms near-orthogonal).
            coef = self.scale * self.sigma * d[keep] / (self.rank * d.square().sum()).sqrt()
            for layer, (A, B) in noise.items():
                k = keep.to(A.device)
                PA = (A[:half][k] * coef.to(A.device, A.dtype).view(-1, 1, 1)).transpose(0, 1).flatten(1)
                PB = B[:half][k].transpose(0, 1).flatten(1)
                self.direction[layer] = PA, PB, torch.tensor([1.0, -1.0], device=A.device, dtype=A.dtype)
        return step_rel, 0.0

    def stats(self):
        return {"lr": self.update.lr, "tpa_signal": self.signal}
