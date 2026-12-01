from dataclasses import dataclass


@dataclass
class EggrollConfig:
    population: int = 32  # N, must be even: members are antithetic pairs
    rank: int = 1  # R, rank of each member's perturbation
    sigma: float = 1e-3
    lr: float = 1e-3
    prompts_per_step: int = 4  # M, every member is scored on the same M prompts
    steps: int = 200
    max_new_tokens: int = 256
    eval_every: int = 10
    eval_batch_size: int = 64
    seed: int = 0
    fitness: str = "zscore"  # zscore: standardise within the generation; pair: antithetic gaps on a running scale
    compensate: bool = True  # carry the part of each update lost to half-precision rounding into the next one
    gate: int = 0  # generations in the gated velocity (see VelocityGate); 0 is plain EGGROLL. Takes 2 members for a probe pair
    gate_beta: float = 0.9  # the velocity re-applies past generations decayed by beta^age
    gate_rate: float = 0.1  # rate of the running mean of the probe gap that makes up the velocity's trust
    gate_gain: float = 1.0  # momentum coefficient is clamp(gain * trust, floor, 1) * beta
    gate_floor: float = -1.0  # lowest coefficient; below 0 lets a losing velocity take back part of recent steps, 0 only ever adds
    tpa: bool = False  # two-point adaptation of lr (TwoPointAdaptation); takes 2 members for its probe pair, like --gate
    tpa_scale: float = 1.0  # probe norm relative to an ordinary perturbation
    tpa_smoothing: float = 0.3  # EMA rate of the probe signal
    tpa_damping: float = 16.0  # lr *= exp(signal / damping) each step, signal in [-1, 1]
    tpa_max_factor: float = 10.0  # lr stays within [lr / factor, lr * factor]
