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
    momentum: float = 0.0  # beta, history momentum re-applies past generations' mutations decayed by beta^age; 0 is off
    momentum_window: int = 0  # generations history momentum keeps; 0 keeps every one (memory grows without bound)
    momentum_normalize: bool = True  # scale history momentum so each generation is applied once in total; False also multiplies lr by 1 + beta + ...
    fitness: str = "zscore"  # zscore: standardise within the generation; pair: antithetic gaps on a running scale
    compensate: bool = True  # carry the part of each update lost to half-precision rounding into the next one
