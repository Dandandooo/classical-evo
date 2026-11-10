def signal_stats(rewards, weights):
    """How much a generation's rewards [N, M] (member x prompt) say, and what the fitness shaper made of them:
    flipped      share of (member, prompt) outcomes differing from that prompt's most common one, i.e. how often a
                 perturbation changed anything at all
    tied         share of members whose mean reward is the population's most common one
    pairs_split  share of antithetic pairs (i, i + N/2) whose two members scored differently; only these move the mean
    fit_std      std of the members' mean rewards, the denominator a z-score divides by
    weight_max   largest |update weight|; near sqrt(N) means a single member is driving the whole step"""
    rewards = rewards.float()
    f = rewards.mean(1)
    h = len(f) // 2
    return {
        "flipped": (rewards != rewards.mode(0).values).float().mean().item(),
        "tied": (f == f.mode().values).float().mean().item(),
        "pairs_split": (f[:h] != f[h:]).float().mean().item(),
        "fit_std": f.std().item(),
        "weight_max": weights.abs().max().item(),
    }
