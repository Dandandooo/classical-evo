import torch


class MutationMomentum:
    """Carries the `carry` strongest antithetic pairs into the next generation in place of fresh samples, so a direction
    keeps being pushed for as long as it re-tests well. Strength is d_j = z_j - z_{j+N/2}; a kept pair is oriented so
    its + member won and scaled by gain 1 + alpha |d_j|, always applied to the unscaled base so gains never compound.
    The noise generator samples N - 2*carry members and extend() fills the rest, giving the layout
    A = [fresh, kept, -fresh, -kept], B = [fresh, kept, fresh, kept]. Before the first observe() kept pairs are zero."""

    def __init__(self, carry, alpha):
        self.carry, self.alpha = carry, alpha
        self.kept = {}  # layer -> (A_base [k, out, R], B [k, in, R])
        self.gain = None  # [k], gain of the kept pairs in the current population

    def extend(self, layer, A, B):
        h, k = len(A) // 2, self.carry
        if layer in self.kept:
            Ak, Bk = self.kept[layer]
            Ak = Ak * self.gain.to(Ak).view(-1, 1, 1)
        else:
            Ak, Bk = A.new_zeros(k, *A.shape[1:]), B.new_zeros(k, *B.shape[1:])
        return torch.cat([A[:h], Ak, A[h:], -Ak]), torch.cat([B[:h], Bk, B[h:], Bk])

    def observe(self, noise, weights):
        h, k = len(weights) // 2, self.carry
        d = (weights[:h] - weights[h:]).float()
        g = torch.ones(h)
        if self.gain is not None:
            g[h - k:] = self.gain
        top = d.abs().topk(k).indices
        scale = d[top].sign() / g[top]
        for layer, (A, B) in noise.items():
            i = top.to(A.device)
            self.kept[layer] = (A[i] * scale.to(A).view(-1, 1, 1), B[i])
        self.gain = 1 + self.alpha * d[top].abs()
