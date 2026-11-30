import torch


class SGDUpdate:
    """W += lr / (N sqrt(R)) * sum_i f_i A_i B_i^T, applied in place without storing gradients."""

    def __init__(self, lr, rank):
        self.lr, self.rank = lr, rank
        self.step_rel = None  # diagnostic: ||step|| / ||W|| over all perturbed layers, from the last call

    @torch.no_grad()
    def __call__(self, noise, weights):
        step_sq = weight_sq = 0.0
        for layer, (A, B) in noise.items():
            f = weights.to(device=A.device, dtype=torch.float32)
            step = self.lr / (len(f) * self.rank**0.5) * torch.einsum("n,nor,nir->oi", f, A.float(), B.float())
            step_sq += step.square().sum().item()
            weight_sq += layer.weight.float().square().sum().item()
            layer.weight += step.to(layer.weight.dtype)
        self.step_rel = (step_sq / weight_sq) ** 0.5 if weight_sq else None
