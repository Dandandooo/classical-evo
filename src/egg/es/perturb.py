import torch


class LowRankPerturbation:
    """Member i sees W + scale * A_i B_i^T, computed by a forward hook as x W^T + scale * (x B_i) A_i^T so the perturbed
    weights are never materialised. Batch rows must be grouped by member: rows [i*b, (i+1)*b) belong to member i.
    With `probes` = P > 0 the batch holds P more members after the noise ones. They see W + s_p * PA PB^T for the
    factors (PA [out, K], PB [in, K]) and signs s [P] given to set() as probes[layer], or plain W without them.
    With no noise set the hooks are a no-op and the model is the unperturbed mean."""

    def __init__(self, layers, sigma, rank, probes=0):
        self.sigma, self.rank, self.extra = sigma, rank, probes
        self.noise, self.probes = {}, {}
        self.handles = [l.register_forward_hook(self.hook) for l in layers]

    def scale(self, layer):  # override for per-layer scaling
        return self.sigma / self.rank**0.5

    def hook(self, mod, inp, out):
        if mod in self.noise:
            A, B = self.noise[mod]
            n = len(A)
            x = inp[0].reshape(n + self.extra, -1, inp[0].shape[-1])
            o = out.reshape(len(x), -1, out.shape[-1])
            parts = [o[:n] + self.scale(mod) * (x[:n] @ B) @ A.transpose(1, 2)]
            if self.extra:
                if mod in self.probes:
                    PA, PB, s = self.probes[mod]
                    parts.append(o[n:] + s.view(-1, 1, 1) * ((x[n:] @ PB) @ PA.T))
                else:
                    parts.append(o[n:])
            return torch.cat(parts).view(out.shape)

    def set(self, noise, probes=None):
        self.noise, self.probes = noise, probes or {}

    def clear(self):
        self.noise, self.probes = {}, {}

    def remove(self):
        for h in self.handles:
            h.remove()
