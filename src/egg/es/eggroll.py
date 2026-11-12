from egg.es.diagnostics import signal_stats
from egg.es.fitness import FITNESS
from egg.es.layers import linear_layers
from egg.es.noise import LowRankNoise
from egg.es.perturb import LowRankPerturbation
from egg.es.subspace import SubspaceNoise, SubspaceUpdate
from egg.es.update import SGDUpdate


class EggrollES:
    """One ES step is perturb() -> evaluate the population -> step(rewards). Each stage is a swappable component:
    noise (how perturbations are sampled), perturbation (how they are applied), fitness (rewards -> member weights),
    update (member weights -> parameter change)."""

    def __init__(self, layers, noise, perturbation, fitness, update):
        self.layers, self.noise, self.perturbation, self.fitness, self.update = layers, noise, perturbation, fitness, update
        self.current = None

    @classmethod
    def from_config(cls, model, config, layers=None):
        layers = layers if layers is not None else linear_layers(model)
        if config.subspace > 0:
            noise = SubspaceNoise(config.population, config.subspace, config.seed, refresh=config.subspace_refresh)
            return cls(layers, noise, LowRankPerturbation(layers, config.sigma, config.subspace),
                       FITNESS[config.fitness](),
                       SubspaceUpdate(config.lr, noise, config.subspace_optimizer, config.beta1, config.beta2,
                                      compensate=config.compensate))
        return cls(layers,
                   LowRankNoise(config.population, config.rank, config.seed),
                   LowRankPerturbation(layers, config.sigma, config.rank),
                   FITNESS[config.fitness](),
                   SGDUpdate(config.lr, config.rank, config.compensate))

    def perturb(self):
        self.current = {l: self.noise.sample(l) for l in self.layers}
        self.perturbation.set(self.current)

    def step(self, rewards):
        """rewards: [N, M] tensor, member x prompt. Returns diagnostics of the step, see `signal_stats`."""
        self.perturbation.clear()
        weights = self.fitness(rewards)
        step_rel = self.update(self.current, weights)
        self.current = None
        return {**signal_stats(rewards, weights), "step_rel": step_rel}
