from egg.es.diagnostics import signal_stats
from egg.es.fitness import FITNESS
from egg.es.gate import VelocityGate
from egg.es.layers import linear_layers
from egg.es.noise import LowRankNoise
from egg.es.perturb import LowRankPerturbation
from egg.es.stepsize import TwoPointAdaptation
from egg.es.update import SGDUpdate


class EggrollES:
    """One ES step is perturb() -> evaluate the population -> step(rewards). Each stage is a swappable component:
    noise (how perturbations are sampled), perturbation (how they are applied), fitness (rewards -> member weights),
    update (member weights -> parameter change). An optional gate (see VelocityGate) adds momentum to the update and
    takes the last `gate.members` population slots for its probes, so noise then samples only the others."""

    def __init__(self, layers, noise, perturbation, fitness, update, gate=None):
        self.layers, self.noise, self.perturbation, self.fitness, self.update = layers, noise, perturbation, fitness, update
        self.gate = gate
        self.current = None

    @classmethod
    def from_config(cls, model, config, layers=None):
        layers = layers if layers is not None else linear_layers(model)
        update = SGDUpdate(config.lr, config.rank, config.compensate)
        gate = VelocityGate(update, config.sigma, config.rank, config.gate, config.gate_beta, config.gate_rate,
                            config.gate_gain, config.gate_floor) if config.gate > 0 else None
        if config.tpa:  # same interface and probe slots as the gate, so the two cannot be combined
            assert gate is None, "--tpa and --gate both use the probe pair; pick one"
            gate = TwoPointAdaptation(update, config.sigma, config.rank, config.tpa_scale, config.tpa_smoothing,
                                      config.tpa_damping, config.tpa_max_factor)
        probes = gate.members if gate else 0
        return cls(layers,
                   LowRankNoise(config.population - probes, config.rank, config.seed),
                   LowRankPerturbation(layers, config.sigma, config.rank, probes),
                   FITNESS[config.fitness](),
                   update,
                   gate)

    def perturb(self):
        self.current = {l: self.noise.sample(l) for l in self.layers}
        self.perturbation.set(self.current, self.gate.probes() if self.gate else None)

    def step(self, rewards):
        """rewards: [N, M] tensor, member x prompt. Returns diagnostics of the step, see `signal_stats`."""
        self.perturbation.clear()
        if self.gate is None:
            weights = self.fitness(rewards)
            stats = {"step_rel": self.update(self.current, weights)}
        else:
            members = rewards[:len(rewards) - self.gate.members]
            weights = self.fitness(members)
            self.gate.adapt(rewards)
            step_rel, vel_rel = self.gate.step(self.current, weights)
            stats = {"step_rel": step_rel, "vel_rel": vel_rel, **self.gate.stats()}
            rewards = members
        self.current = None
        return {**signal_stats(rewards, weights), **stats}
