from egg.es.fitness import ZScoreFitness
from egg.es.layers import linear_layers
from egg.es.noise import LowRankNoise
from egg.es.perturb import LowRankPerturbation
from egg.es.stepsize import TwoPointAdaptation
from egg.es.update import SGDUpdate


class EggrollES:
    """One ES step is perturb() -> evaluate the population -> step(rewards). Each stage is a swappable component:
    noise (how perturbations are sampled), perturbation (how they are applied), fitness (rewards -> member weights),
    update (member weights -> parameter change), and optionally stepsize (adapts the update's lr between steps,
    taking the last `stepsize.members` population slots for its probes)."""

    def __init__(self, layers, noise, perturbation, fitness, update, stepsize=None):
        self.layers, self.noise, self.perturbation, self.fitness, self.update = layers, noise, perturbation, fitness, update
        self.stepsize = stepsize
        self.current = None

    @classmethod
    def from_config(cls, model, config, layers=None):
        layers = layers if layers is not None else linear_layers(model)
        update = SGDUpdate(config.lr, config.rank)
        stepsize = TwoPointAdaptation(update, config.sigma, config.rank, config.tpa_scale, config.tpa_smoothing,
                                      config.tpa_damping, config.tpa_max_factor) if config.tpa else None
        return cls(layers,
                   LowRankNoise(config.population - (stepsize.members if stepsize else 0), config.rank, config.seed),
                   LowRankPerturbation(layers, config.sigma, config.rank),
                   ZScoreFitness(),
                   update,
                   stepsize)

    def perturb(self):
        self.current = {l: self.noise.sample(l) for l in self.layers}
        self.perturbation.set(self.current, self.stepsize.probes(self.layers) if self.stepsize else None)

    def step(self, rewards):
        """rewards: [N, M] tensor, member x prompt. Returns extra metrics to log."""
        self.perturbation.clear()
        if self.stepsize is None:
            self.update(self.current, self.fitness(rewards))
            self.current = None
            return {}
        weights = self.fitness(rewards[:len(rewards) - self.stepsize.members])
        self.stepsize.adapt(rewards)
        self.update(self.current, weights)
        self.stepsize.observe(self.current, weights)
        self.current = None
        return self.stepsize.stats()
