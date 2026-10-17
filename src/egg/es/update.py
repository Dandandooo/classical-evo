import torch


class SGDUpdate:
    """W += lr / (N sqrt(R)) * sum_i f_i A_i B_i^T, applied in place without storing gradients."""

    def __init__(self, lr, rank):
        self.lr, self.rank = lr, rank

    @torch.no_grad()
    def __call__(self, noise, weights):
        for layer, (A, B) in noise.items():
            f = weights.to(device=A.device, dtype=torch.float32)
            step = self.lr / (len(f) * self.rank**0.5) * torch.einsum("n,nor,nir->oi", f, A.float(), B.float())
            layer.weight += step.to(layer.weight.dtype)
