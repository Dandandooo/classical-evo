import torch

from egg.es import EggrollES
from egg.rollout import Generator


class EggrollTrainer:
    """Runs ES on a preprocessed dataset: each step, N perturbed members generate for the same M prompts and are scored
    by the reward functions (TRL-style, summed). The dataset needs `input_ids`; its other columns go to the rewards.
    Metrics are printed and, given a `tracker` (see `egg.tracking.Tracker`), recorded for comparing runs."""

    def __init__(self, model, tokenizer, reward_funcs, args, train_dataset, eval_dataset=None, es=None, tracker=None):
        self.model, self.reward_funcs, self.args, self.tracker = model.eval(), reward_funcs, args, tracker
        self.train_dataset, self.eval_dataset = train_dataset, eval_dataset
        self.es = es if es is not None else EggrollES.from_config(model, args)
        self.generate = Generator(model, tokenizer, args.max_new_tokens)

    def rewards(self, batch, repeats=1):
        """Rewards for `repeats` copies of the batch, laid out copy-major so rows group by population member."""
        completions = self.generate(batch["input_ids"] * repeats)
        columns = {k: v * repeats for k, v in batch.items() if k != "input_ids"}
        per_func = [f(completions, **columns) for f in self.reward_funcs]
        return torch.tensor([sum(r) for r in zip(*per_func)])

    def batches(self):
        while True:
            yield from self.train_dataset.iter(batch_size=self.args.prompts_per_step, drop_last_batch=True)

    def train(self):
        N, M = self.args.population, self.args.prompts_per_step
        batches = self.batches()
        for step in range(self.args.steps):
            if self.eval_dataset is not None and step % self.args.eval_every == 0:
                self.log(step, test_reward=self.evaluate())
            self.es.perturb()
            rewards = self.rewards(next(batches), repeats=N).view(N, M)
            stats = self.es.step(rewards)
            self.log(step, train_reward=rewards.mean().item(), **(stats or {}))

    def evaluate(self):
        rewards = [self.rewards(b) for b in self.eval_dataset.iter(batch_size=self.args.eval_batch_size)]
        return torch.cat(rewards).mean().item()

    def log(self, step, **metrics):
        print(f"step {step} " + " ".join(f"{k} {v:.4g}" for k, v in metrics.items()), flush=True)
        if self.tracker is not None:
            self.tracker.log(step, **metrics)
