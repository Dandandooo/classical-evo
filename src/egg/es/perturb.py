class LowRankPerturbation:
    """Member i sees W + scale * A_i B_i^T, computed by a forward hook as x W^T + scale * (x B_i) A_i^T so the perturbed
    weights are never materialised. Batch rows must be grouped by member: rows [i*b, (i+1)*b) belong to member i.
    Optional guides (PA [out, K], PB [in, K], S [N, K]) per layer add a term in a basis shared by all members,
    scale * PA diag(S_i) PB^T, which costs one rank-K product for the whole batch.
    With no noise set the hooks are a no-op and the model is the unperturbed mean."""

    def __init__(self, layers, sigma, rank):
        self.sigma, self.rank = sigma, rank
        self.noise, self.guides = {}, {}
        self.handles = [l.register_forward_hook(self.hook) for l in layers]

    def scale(self, layer):  # override for per-layer scaling
        return self.sigma / self.rank**0.5

    def hook(self, mod, inp, out):
        if mod in self.noise:
            A, B = self.noise[mod]
            x = inp[0].reshape(len(A), -1, inp[0].shape[-1])
            delta = (x @ B) @ A.transpose(1, 2)
            if mod in self.guides:
                PA, PB, S = self.guides[mod]
                delta = delta + ((x @ PB) * S.unsqueeze(1)) @ PA.T
            return out + (self.scale(mod) * delta).view(out.shape)

    def set(self, noise, guides=None):
        self.noise, self.guides = noise, guides or {}

    def clear(self):
        self.noise, self.guides = {}, {}

    def remove(self):
        for h in self.handles:
            h.remove()
