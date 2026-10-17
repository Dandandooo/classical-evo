class LowRankPerturbation:
    """Member i sees W + scale * A_i B_i^T, computed by a forward hook as x W^T + scale * (x B_i) A_i^T so the perturbed
    weights are never materialised. Batch rows must be grouped by member: rows [i*b, (i+1)*b) belong to member i.
    With no noise set the hooks are a no-op and the model is the unperturbed mean."""

    def __init__(self, layers, sigma, rank):
        self.sigma, self.rank = sigma, rank
        self.noise = {}
        self.handles = [l.register_forward_hook(self.hook) for l in layers]

    def scale(self, layer):  # override for per-layer scaling
        return self.sigma / self.rank**0.5

    def hook(self, mod, inp, out):
        if mod in self.noise:
            A, B = self.noise[mod]
            x = inp[0].reshape(len(A), -1, inp[0].shape[-1])
            return out + (self.scale(mod) * (x @ B) @ A.transpose(1, 2)).view(out.shape)

    def set(self, noise):
        self.noise = noise

    def clear(self):
        self.noise = {}

    def remove(self):
        for h in self.handles:
            h.remove()
