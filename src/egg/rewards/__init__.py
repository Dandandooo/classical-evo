"""Reward functions follow TRL's convention, reward(completions, **dataset_columns) -> list[float], so the same ones
can be passed to TRL trainers for baselines."""

from egg.rewards.math import extract_number, numeric_match
