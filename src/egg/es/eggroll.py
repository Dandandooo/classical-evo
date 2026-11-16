from egg.es.diagnostics import signal_stats
from egg.es.fitness import FITNESS
from egg.es.guided import MomentumGuide
from egg.es.layers import linear_layers
from egg.es.noise import LowRankNoise
from egg.es.perturb import LowRankPerturbation
from egg.es.update import SGDUpdate


class EggrollES:
    """One ES step is perturb() -> evaluate the population -> step(rewards). Each stage is a swappable component:
    noise (how perturbations are sampled), perturbation (how they are applied), fitness (rewards -> member weights),
    update (member weights -> parameter change). An optional guide (see MomentumGuide) mixes past update directions
    into every member's perturbation and re-applies them by what the members' rewards say about them."""

    def __init__(self, layers, noise, perturbation, fitness, update, guide=None):
        self.layers, self.noise, self.perturbation, self.fitness, self.update = layers, noise, perturbation, fitness, update
        self.guide = guide
        self.current = None

    @classmethod
    def from_config(cls, model, config, layers=None):
        layers = layers if layers is not None else linear_layers(model)
        return cls(layers,
                   LowRankNoise(config.population, config.rank, config.seed),
                   LowRankPerturbation(layers, config.sigma, config.rank),
                   FITNESS[config.fitness](),
                   SGDUpdate(config.lr, config.rank, config.compensate),
                   MomentumGuide(config.guide, config.guide_alpha, config.seed + 1) if config.guide > 0 else None)

    def perturb(self):
        self.current = {l: self.noise.sample(l) for l in self.layers}
        if self.guide is None or not self.guide.count:
            return self.perturbation.set(self.current)
        self.guide.draw(self.noise.population)
        self.current = {l: (A * self.guide.mix(), B) for l, (A, B) in self.current.items()}
        self.perturbation.set(self.current, self.guide.guides())

    def step(self, rewards):
        """rewards: [N, M] tensor, member x prompt. Returns diagnostics of the step, see `signal_stats`."""
        self.perturbation.clear()
        weights = self.fitness(rewards)
        if self.guide is None:
            stats = {"step_rel": self.update(self.current, weights)}
        else:
            step_rel, guide_rel = self.guide.step(self.update, self.current, weights)
            stats = {"step_rel": step_rel, "guide_rel": guide_rel, **self.guide.stats()}
        self.current = None
        return {**signal_stats(rewards, weights), **stats}
