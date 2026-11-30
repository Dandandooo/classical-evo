class LowRankPerturbation:
    """Member i sees W + scale * A_i B_i^T, computed by a forward hook as x W^T + scale * (x B_i) A_i^T so the perturbed
    weights are never materialised. Batch rows must be grouped by member: rows [i*b, (i+1)*b) belong to member i.
    Optional probes (A [P, out, K], B [P, in, K]) are P extra members after the noise ones, seeing W + A_p B_p^T.
    With no noise set the hooks are a no-op and the model is the unperturbed mean."""

    def __init__(self, layers, sigma, rank):
        self.sigma, self.rank = sigma, rank
        self.noise, self.probes = {}, {}
        self.handles = [l.register_forward_hook(self.hook) for l in layers]

    def scale(self, layer):  # override for per-layer scaling
        return self.sigma / self.rank**0.5

    def hook(self, mod, inp, out):
        if mod in self.noise:
            A, B = self.noise[mod]
            PA, PB = self.probes.get(mod, (A[:0], B[:0]))
            n = len(A)
            x = inp[0].reshape(n + len(PA), -1, inp[0].shape[-1])
            o = out.view(len(x), -1, out.shape[-1])  # added to in place: no output-sized temporaries
            o[:n].baddbmm_(x[:n] @ B, A.transpose(1, 2), alpha=self.scale(mod))
            if len(PA):
                o[n:].baddbmm_(x[n:] @ PB, PA.transpose(1, 2))

    def set(self, noise, probes=None):
        self.noise, self.probes = noise, probes or {}

    def clear(self):
        self.noise, self.probes = {}, {}

    def remove(self):
        for h in self.handles:
            h.remove()
