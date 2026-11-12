from egg.es.diagnostics import signal_stats
from egg.es.fitness import FITNESS
from egg.es.layers import linear_layers
from egg.es.momentum import MutationMomentum
from egg.es.noise import LowRankNoise
from egg.es.perturb import LowRankPerturbation
from egg.es.update import SGDUpdate


class EggrollES:
    """One ES step is perturb() -> evaluate the population -> step(rewards). Each stage is a swappable component:
    noise (how perturbations are sampled), perturbation (how they are applied), fitness (rewards -> member weights),
    update (member weights -> parameter change). An optional momentum carries members over between generations, in
    which case noise samples only the fresh ones."""

    def __init__(self, layers, noise, perturbation, fitness, update, momentum=None):
        self.layers, self.noise, self.perturbation, self.fitness, self.update = layers, noise, perturbation, fitness, update
        self.momentum = momentum
        self.current = None

    @classmethod
    def from_config(cls, model, config, layers=None):
        layers = layers if layers is not None else linear_layers(model)
        return cls(layers,
                   LowRankNoise(config.population - 2 * config.carry, config.rank, config.seed),
                   LowRankPerturbation(layers, config.sigma, config.rank),
                   FITNESS[config.fitness](),
                   SGDUpdate(config.lr, config.rank, config.compensate),
                   MutationMomentum(config.carry, config.carry_gain, config.carry_compound, config.carry_max_gain,
                                    config.carry_scale_eval) if config.carry > 0 else None)

    def perturb(self):
        self.current = {l: self.noise.sample(l) for l in self.layers}
        if self.momentum is not None:
            self.current = {l: self.momentum.extend(l, *n) for l, n in self.current.items()}
        self.perturbation.set(self.current)

    def step(self, rewards):
        """rewards: [N, M] tensor, member x prompt. Returns diagnostics of the step, see `signal_stats`."""
        self.perturbation.clear()
        weights = self.fitness(rewards)
        step_rel = self.update(self.current, weights if self.momentum is None else self.momentum.weigh(weights))
        retest = self.momentum.observe(self.current, weights) if self.momentum is not None else {}
        self.current = None
        return {**signal_stats(rewards, weights), "step_rel": step_rel, **retest}
