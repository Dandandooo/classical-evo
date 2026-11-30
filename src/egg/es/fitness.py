import torch


class ZScoreFitness:
    """Turns rewards [N, M] (member x prompt) into per-member update weights [N]: mean over prompts, then standardise.
    Keeping the per-prompt matrix lets other shapers (e.g. lexicase selection) look at individual cases."""

    def __call__(self, rewards):
        f = rewards.mean(1)
        return (f - f.mean()) / (f.std() + 1e-8)


def centered_ranks(v):
    """Ranks of v mapped linearly onto [-1, 1], ties sharing their average rank, so equal values get equal weight."""
    less = (v[None, :] < v[:, None]).sum(1)
    equal = (v[None, :] == v[:, None]).sum(1)
    rank = less + (equal - 1) / 2  # 0-based average rank
    return (2 * rank / (len(v) - 1) - 1).float()


class RankFitness:
    """Centered-rank fitness shaping (Salimans et al. 2017; NES utilities): a member's weight depends only on where its
    mean reward ranks, so weights are bounded and one lucky member cannot dominate the step.

    pairwise=False ranks the member means f_i. That assumes every member saw the same prompts; with per-pair prompts
    it mixes prompt difficulty into the ranking.
    pairwise=True ranks each member's advantage over its antithetic partner, f_i - f_{i +- N/2}. The partner shares
    the member's prompts, so difficulty cancels, and the weights are antisymmetric: a tied pair gets zero.

    Weights span [-1, 1] and are not renormalised per generation, unlike ZScoreFitness: a generation in which few
    pairs split moves less (in practice almost every pair splits, so steps are near constant). Measured on
    Qwen3.5-2B / GSM8K, the step at equal lr is 0.75x ZScoreFitness's; matching step size needs ~1.33x the lr. 1.7x
    (the naive estimate from the weights' spread) overshoots and degrades the model; see docs/pair_rank.md."""

    def __init__(self, pairwise=False):
        self.pairwise = pairwise

    def __call__(self, rewards):
        f = rewards.mean(1)
        if self.pairwise:
            f = f - f.roll(len(f) // 2)
        return centered_ranks(f)


FITNESS = {"zscore": ZScoreFitness, "rank": RankFitness, "gap_rank": lambda: RankFitness(pairwise=True)}
