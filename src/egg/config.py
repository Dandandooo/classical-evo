from dataclasses import dataclass


@dataclass
class EggrollConfig:
    population: int = 32  # N, must be even: members are antithetic pairs
    rank: int = 1  # R, rank of each member's perturbation
    sigma: float = 1e-3
    lr: float = 1e-3
    prompts_per_step: int = 4  # M, prompts each member is scored on
    pair_prompts: bool = False  # each antithetic pair gets its own M prompts (N/2 * M per step) instead of all sharing M
    fitness: str = "zscore"  # zscore | rank (centered ranks of member means) | gap_rank (ranks of the gap to the partner)
    steps: int = 200
    max_new_tokens: int = 256
    eval_every: int = 10
    eval_batch_size: int = 64
    seed: int = 0
    momentum: float = 0.0  # beta, history momentum re-applies past generations' mutations decayed by beta^age; 0 is off
    momentum_window: int = 0  # generations history momentum keeps; 0 keeps every one (memory grows without bound)
    carry: int = 0  # antithetic pairs carried into the next generation by mutation momentum; 0 is plain EGGROLL
    carry_gain: float = 0.1  # alpha, a carried pair is scaled by 1 + alpha * its fitness gap
