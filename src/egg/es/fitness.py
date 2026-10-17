class ZScoreFitness:
    """Turns rewards [N, M] (member x prompt) into per-member update weights [N]: mean over prompts, then standardise.
    Keeping the per-prompt matrix lets other shapers (e.g. lexicase selection) look at individual cases."""

    def __call__(self, rewards):
        f = rewards.mean(1)
        return (f - f.mean()) / (f.std() + 1e-8)
