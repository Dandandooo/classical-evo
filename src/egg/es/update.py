import torch


class SGDUpdate:
    """W += lr / (N sqrt(R)) * sum_i f_i A_i B_i^T, applied in place without storing gradients.
    Half-precision weights cannot hold a small step: a bfloat16 entry near 0.05 moves in units of 2.4e-4, so a step
    below half of that is rounded away and one above it overshoots. With `compensate` the part of each step lost to
    rounding is kept per layer (in the weights' dtype, so it costs one extra copy of them) and added to the next step,
    which makes the weights track the exact sum of steps to within one rounding unit.
    Returns the size of the step relative to the weights it changed, ||dW|| / ||W|| over all layers.
    Subclasses override step() to turn a layer's noise and weights into a different dense step."""

    def __init__(self, lr, rank, compensate=True):
        self.lr, self.rank, self.compensate = lr, rank, compensate
        self.residual = {}

    def step(self, layer, A, B, f):
        return self.lr / (len(f) * self.rank**0.5) * torch.einsum("n,nor,nir->oi", f, A.float(), B.float())

    @torch.no_grad()
    def __call__(self, noise, weights):
        step_sq = weight_sq = 0.0
        for layer, (A, B) in noise.items():
            step = self.step(layer, A, B, weights.to(device=A.device, dtype=torch.float32))
            W = layer.weight
            old = W.float()
            step_sq += step.square().sum().item()
            weight_sq += old.square().sum().item()
            if self.compensate and W.dtype != torch.float32:
                if layer in self.residual:
                    step += self.residual[layer].float()
                W.copy_((old + step).to(W.dtype))
                self.residual[layer] = (step - (W.float() - old)).to(W.dtype)
            else:
                W += step.to(W.dtype)
        return (step_sq / weight_sq) ** 0.5 if weight_sq else 0.0
