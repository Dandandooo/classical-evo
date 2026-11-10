from collections import deque


class HistoryMomentum:
    """Wraps an update so every past generation's mutations keep pushing: each step re-applies the stored
    (noise, weights) of earlier generations with their weights decayed by beta^age, i.e.
    W += sum_t beta^t * update(noise_{-t}, weights_{-t}). Relies on the update being linear in the weights.
    window bounds how many generations are kept; 0 keeps all of them, which grows memory without bound since every
    generation's factors stay resident on the device."""

    def __init__(self, update, beta, window=0):
        self.update, self.beta = update, beta
        self.history = deque(maxlen=window or None)

    def __call__(self, noise, weights):
        self.history.append((noise, weights))
        for age, (n, w) in enumerate(reversed(self.history)):
            self.update(n, w * self.beta**age)
