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
    guide: int = 0  # past update directions mixed into every perturbation (see MomentumGuide); 0 is plain EGGROLL
    guide_alpha: float = 0.5  # share of a perturbation's variance spent on those directions
