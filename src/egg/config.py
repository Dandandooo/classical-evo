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
    carry: int = 0  # antithetic pairs carried into the next generation by mutation momentum; 0 is plain EGGROLL
    carry_gain: float = 0.1  # alpha, a carried pair is scaled by 1 + alpha * its fitness gap
    carry_compound: bool = False  # a carried pair that wins again multiplies its previous gain instead of restarting it
    carry_max_gain: float = 4.0  # cap on a carried pair's gain
    carry_scale_eval: bool = True  # gain scales the carried pair's perturbation (and so its update); False scales only its update weight
    fitness: str = "zscore"  # zscore: standardise within the generation; pair: antithetic gaps on a running scale
    compensate: bool = True  # carry the part of each update lost to half-precision rounding into the next one
