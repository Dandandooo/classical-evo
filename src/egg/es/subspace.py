import torch

from egg.es.noise import NoiseGenerator
from egg.es.update import SGDUpdate


class SubspaceNoise(NoiseGenerator):
    """Persistent-subspace perturbations: each layer has bases U [out, r] and V [in, r] shared by every member and kept
    across generations, and member i only samples a core C_i [r, r], its perturbation being U C_i V^T. The search
    space is then r^2 numbers per layer instead of out * in, small enough that successive generations measure the same
    coordinates again and their evidence can be accumulated (see SubspaceUpdate).
    Fits the usual contract with A_i = U C_i and B_i = V. U is scaled by 1 / sqrt(r) so that with the perturbation's
    sigma / sqrt(r) an entry of the perturbation has standard deviation sigma, as for LowRankNoise.
    With `refresh` > 0 a layer's bases are redrawn every that many generations, so the search is not confined to one
    subspace for the whole run; version[layer] counts the redraws so the update can drop its stale state."""

    def __init__(self, population, rank, seed=0, dtype=torch.bfloat16, refresh=0):
        super().__init__(population, rank, seed, dtype)
        self.refresh = refresh
        self.basis, self.core, self.version, self.age = {}, {}, {}, {}

    def draw(self, n, rows, g, device):
        return torch.randn(n, rows, self.rank, generator=g, device=device, dtype=self.dtype)

    def sample(self, layer):
        device, half = layer.weight.device, self.population // 2
        g = self.generator(device)
        if layer not in self.basis or (self.refresh and self.age[layer] == self.refresh):
            U = self.draw(1, layer.out_features, g, device)[0] / self.rank**0.5
            self.basis[layer] = (U, self.draw(1, layer.in_features, g, device)[0])
            self.version[layer] = self.version.get(layer, -1) + 1
            self.age[layer] = 0
        self.age[layer] += 1
        U, V = self.basis[layer]
        C = self.draw(half, self.rank, g, device)
        self.core[layer] = C
        A = U @ C
        return torch.cat([A, -A]), V.expand(self.population, -1, -1)


class SubspaceUpdate(SGDUpdate):
    """Update in the core coordinates of SubspaceNoise: W += U D V^T, D [r, r] coming from the core-space estimate
    G = 1/N sum_j (f_j - f_{j+N/2}) C_j.
    sgd:  D = lr / sqrt(r) * G, exactly the step SGDUpdate takes on these factors (and the same size as a full-space
          step at this lr); the control that isolates what confining the search to the subspace does by itself.
    adam: D = lr / sqrt(r) * m / (sqrt(v) + eps) with m, v running means of G and G^2 (bias-corrected). A coordinate
          whose estimates keep agreeing moves at the full rate, one whose estimates are noise moves at about
          sqrt((1 - beta1) / (1 + beta1)) of it, so accumulated evidence, not one generation's luck, sets the step.
          lr is then the per-entry size of a fully consistent step, to be read against sigma.
    State is r^2 numbers per layer, and is dropped when the noise redraws that layer's bases."""

    def __init__(self, lr, noise, optimizer="adam", beta1=0.9, beta2=0.99, eps=1e-8, compensate=True):
        super().__init__(lr, noise.rank, compensate)
        self.noise, self.optimizer, self.beta1, self.beta2, self.eps = noise, optimizer, beta1, beta2, eps
        self.state = {}  # layer -> (version, steps, m, v)

    def step(self, layer, A, B, f):
        if self.optimizer == "sgd":
            return super().step(layer, A, B, f)
        h = len(f) // 2
        U, V = (x.float() for x in self.noise.basis[layer])
        G = torch.einsum("n,nab->ab", f[:h] - f[h:], self.noise.core[layer].float()) / len(f)
        version, steps, m, v = self.state.get(layer, (None, 0, 0.0, 0.0))
        if version != self.noise.version[layer]:
            steps, m, v = 0, torch.zeros_like(G), torch.zeros_like(G)
        steps += 1
        m = self.beta1 * m + (1 - self.beta1) * G
        v = self.beta2 * v + (1 - self.beta2) * G.square()
        self.state[layer] = (self.noise.version[layer], steps, m, v)
        D = (m / (1 - self.beta1**steps)) / ((v / (1 - self.beta2**steps)).sqrt() + self.eps)
        return self.lr / self.rank**0.5 * U @ D @ V.T
