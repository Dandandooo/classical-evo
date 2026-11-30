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
    tpa: bool = False  # two-point adaptation of lr; spends 2 of the N members on probes along the previous update
    tpa_scale: float = 1.0  # probe norm relative to an ordinary perturbation
    tpa_smoothing: float = 0.3  # EMA rate of the probe signal
    tpa_damping: float = 16.0  # lr *= exp(signal / damping) each step, signal in [-1, 1]
    tpa_max_factor: float = 10.0  # lr stays within [lr / factor, lr * factor]
