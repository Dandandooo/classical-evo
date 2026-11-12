from collections import deque


class HistoryMomentum:
    """Wraps an update so every past generation's mutations keep pushing: each step re-applies the stored
    (noise, weights) of earlier generations with their weights decayed by beta^age, i.e.
    W += c * sum_t beta^t * update(noise_{-t}, weights_{-t}). Relies on the update being linear in the weights.
    window bounds how many generations are kept; 0 keeps all of them, which grows memory without bound since every
    generation's factors stay resident on the device.
    With `normalize`, c = 1 / (1 + beta + ... + beta^(window-1)) (1 - beta for an unbounded window), so a generation is
    applied once in total over its lifetime and lr means what it means without momentum. Without it c = 1 and
    momentum also multiplies the learning rate by that sum (3.44x for beta 0.9, window 4), which is then what a
    comparison against plain EGGROLL at the same lr measures.
    Returns the relative step size of the newest generation's own contribution."""

    def __init__(self, update, beta, window=0, normalize=True):
        self.update, self.beta = update, beta
        self.history = deque(maxlen=window or None)
        total = (1 - beta**window) / (1 - beta) if window else 1 / (1 - beta)
        self.scale = 1 / total if normalize else 1.0

    def __call__(self, noise, weights):
        self.history.append((noise, weights))
        sizes = [self.update(n, w * self.scale * self.beta**age) for age, (n, w) in enumerate(reversed(self.history))]
        return sizes[0]
