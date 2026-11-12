import torch


class MutationMomentum:
    """Carries the `carry` strongest antithetic pairs into the next generation in place of fresh samples, so a direction
    keeps being pushed for as long as it re-tests well. Strength is d_j = z_j - z_{j+N/2}; a kept pair is oriented so
    its + member won and scaled up by a gain of 1 + alpha |d_j|. With `compound` a pair that wins again in the same
    orientation multiplies its previous gain by that instead, so a direction keeps growing while it keeps winning and
    drops back as soon as its - member wins or it falls out of the top. Gains are capped at max_gain.
    observe() returns how the pairs kept last time did on being tested again: retest_gap, their mean gap now, signed
    so that positive is the same member winning again; retest_win, the share that did (ties count half); and
    selected_gap, the mean gap they were chosen for. If one generation's gap carried no lasting information
    retest_gap would be 0 and retest_win 0.5 however large selected_gap was.
    Where the gain goes: with `scale_eval` the kept pair is evaluated at gain * sigma, which also scales its share of
    the update since the update uses the same factors; without it the pair is re-tested at plain sigma and only its
    update weights are scaled, via weigh(). Gains are always applied to the unscaled base, so nothing compounds by
    accident.
    The noise generator samples N - 2*carry members and extend() fills the rest, giving the layout
    A = [fresh, kept, -fresh, -kept], B = [fresh, kept, fresh, kept]. Before the first observe() kept pairs are zero."""

    def __init__(self, carry, alpha, compound=False, max_gain=float("inf"), scale_eval=True):
        self.carry, self.alpha, self.compound, self.max_gain, self.scale_eval = carry, alpha, compound, max_gain, scale_eval
        self.kept = {}  # layer -> (A_base [k, out, R], B [k, in, R])
        self.gain = None  # [k], gain of the kept pairs in the current population
        self.selected = None  # mean |fitness gap| the kept pairs were chosen for

    def eval_gain(self):
        return self.gain if self.scale_eval else torch.ones_like(self.gain)

    def extend(self, layer, A, B):
        h, k = len(A) // 2, self.carry
        if layer in self.kept:
            Ak, Bk = self.kept[layer]
            Ak = Ak * self.eval_gain().to(Ak).view(-1, 1, 1)
        else:
            Ak, Bk = A.new_zeros(k, *A.shape[1:]), B.new_zeros(k, *B.shape[1:])
        return torch.cat([A[:h], Ak, A[h:], -Ak]), torch.cat([B[:h], Bk, B[h:], Bk])

    def weigh(self, weights):
        """Update weights with the kept pairs' gain applied, when it is not already in their factors."""
        if self.scale_eval or self.gain is None:
            return weights
        h, k = len(weights) // 2, self.carry
        w = weights.clone()
        g = self.gain.to(w)
        w[h - k:h] *= g
        w[-k:] *= g
        return w

    def observe(self, noise, weights):
        h, k = len(weights) // 2, self.carry
        d = (weights[:h] - weights[h:]).float().cpu()
        stats = {}
        if self.gain is not None:  # the kept slots held real pairs, oriented so their + member won last time
            again = d[h - k:]
            stats = {"retest_gap": again.mean().item(),
                     "retest_win": ((again > 0).float() + 0.5 * (again == 0).float()).mean().item(),
                     "selected_gap": self.selected}
        g = torch.ones(h)  # gain each pair carried in
        if self.gain is not None:
            g[h - k:] = self.gain
        top = d.abs().topk(k).indices
        e = torch.ones(h)  # gain each pair's factors were scaled by
        if self.gain is not None:
            e[h - k:] = self.eval_gain()
        scale = d[top].sign() / e[top]
        for layer, (A, B) in noise.items():
            i = top.to(A.device)
            self.kept[layer] = (A[i] * scale.to(A).view(-1, 1, 1), B[i])
        gain = 1 + self.alpha * d[top].abs()
        if self.compound:
            # kept pairs are oriented so + won last time; d > 0 means it won again the same way
            g[d <= 0] = 1
            gain = gain * g[top]
        self.gain = gain.clamp(max=self.max_gain)
        self.selected = d[top].abs().mean().item()
        return stats
