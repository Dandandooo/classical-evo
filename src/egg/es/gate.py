import torch


class VelocityGate:
    """Heavy-ball momentum that has to keep earning its coefficient on prompts it has not seen.
    The velocity is what momentum with coefficient beta would re-apply this step: u = sum_{a=1..window} beta^a G_{t-a},
    G being a past generation's update direction. Two population slots are spent on a probe pair at W +/- u, rescaled
    to the size of an ordinary perturbation, and scored on the current prompts, which none of those generations were
    fitted to. Their reward gap, in units of the running RMS gap of ordinary pairs, is averaged over generations into
    `trust` (rate `rate`), and the step is lr * (G_t + gamma * u) with gamma = clamp(gain * trust, floor, 1):
      gamma = 1  plain heavy-ball momentum (history momentum without normalisation),
      gamma = 0  plain EGGROLL on the N - 2 other members; this is where trust stays if the velocity is worth no more
                 than a random direction on fresh prompts,
      gamma < 0  the velocity keeps losing, i.e. recent steps overshot, and part of them is taken back.
    The probe is one direction averaged over window * (N - 2) / 2 pairs and as many prompt batches, so unlike a single
    carried pair it is not the winner of a noisy selection, and its trust is an average over generations rather than
    one re-test.
    Past generations are kept as pair factors: (A_j, B_j) of the + members with coefficients d_j = w_j - w_{j+N/2},
    newest first, window * (N - 2) / 2 pairs per layer."""

    members = 2

    def __init__(self, update, sigma, rank, window=8, beta=0.9, rate=0.1, gain=1.0, floor=-1.0, decay=0.9):
        self.update, self.sigma, self.rank = update, sigma, rank
        self.window, self.beta, self.rate, self.gain, self.floor, self.decay = window, beta, rate, gain, floor, decay
        self.factors = {}  # layer -> (A [K, out, R], B [K, in, R]), K = generations kept * pairs
        self.gaps = []  # per kept generation, newest first: d [pairs]
        self.trust = self.gamma = self.gap = 0.0
        self.mean_sq, self.steps = 0.0, 0

    def coefficients(self):
        """[K], beta^age * d for every kept pair, in the order of the factors."""
        return torch.cat([self.beta ** (age + 1) * d for age, d in enumerate(self.gaps)])

    def probes(self):
        """{layer: (PA [out, K R], PB [in, K R], signs [2])}, the probe pair's weight offsets being +/- PA PB^T, or
        {} while there is no velocity. A pair term has squared norm about R * out * in and a perturbation
        sigma^2 * out * in, and the terms are near-orthogonal, which gives the scale."""
        if not self.gaps:
            return {}
        c = self.coefficients()
        norm = (self.rank * c.square().sum()).sqrt()
        if norm == 0:
            return {}
        c = self.sigma * c / norm
        out = {}
        for layer, (A, B) in self.factors.items():
            PA = (A * c.to(A).view(-1, 1, 1)).transpose(0, 1).flatten(1)
            out[layer] = PA, B.transpose(0, 1).flatten(1), torch.tensor([1.0, -1.0], device=A.device, dtype=A.dtype)
        return out

    def adapt(self, rewards):
        """rewards: [N, M] with the (forward, backward) probes last. Judges the velocity on this generation's prompts."""
        f = rewards.float().mean(1)
        n = len(f) - self.members
        h = n // 2
        self.steps += 1
        self.mean_sq = self.decay * self.mean_sq + (1 - self.decay) * (f[:h] - f[h:n]).square().mean().item()
        if not self.gaps:
            return
        scale = (self.mean_sq / (1 - self.decay**self.steps)) ** 0.5
        self.gap = ((f[n] - f[n + 1]) / scale).item() if scale > 0 else 0.0
        self.trust = (1 - self.rate) * self.trust + self.rate * self.gap
        self.gamma = min(max(self.gain * self.trust, self.floor), 1.0)

    def step(self, noise, weights):
        """Applies lr * (G_t + gamma * u) and then takes this generation into the velocity. Returns the relative
        sizes of the two parts."""
        n = len(weights)
        step_rel = self.update(noise, weights)
        vel_rel = 0.0
        if self.gaps and self.gamma != 0:
            c = self.coefficients()
            # the update divides by the number of weights it is given; G is defined with the n of a generation
            vel_rel = self.update(self.factors, self.gamma * c * len(c) / n)
        h = n // 2
        keep = (self.window - 1) * h
        self.gaps = [(weights[:h] - weights[h:]).float().cpu()] + self.gaps[:self.window - 1]
        for layer, (A, B) in noise.items():
            oldA, oldB = self.factors.get(layer, (A[:0], B[:0]))
            self.factors[layer] = torch.cat([A[:h], oldA[:keep]]), torch.cat([B[:h], oldB[:keep]])
        return step_rel, vel_rel

    def stats(self):
        return {"vel_gap": self.gap, "vel_trust": self.trust, "vel_gamma": self.gamma}
