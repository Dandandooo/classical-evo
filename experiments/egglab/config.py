"""Run settings. A run is a dict of overrides on DEFAULTS; runs in one group must agree on GROUP_KEYS."""
import math

from .selection import get_selection

DEFAULTS = dict(population=16, prompts_per_step=16, rank=4, sigma=1e-3, lr=3.54e-4, lr_schedule="constant",
                steps=40, seed=1, selection="mean", max_new_tokens=512, eval_every=5,
                lex_events=500, lex_epsilon="auto", lex_batch=4, eps_start=0.75, eps_end=0.05, eps_gain=0.15)
GROUP_KEYS = ("population", "prompts_per_step", "steps", "max_new_tokens", "eval_every")   # must match within a group


def full_cfg(cfg):
    return {**DEFAULTS, **cfg}


def run_name(cfg):
    """Unique, readable name; also the key that makes a results file resumable."""
    c = full_cfg(cfg)
    name = (f"{c['selection']}_N{c['population']}_M{c['prompts_per_step']}_r{c['rank']}_s{c['sigma']:g}_lr{c['lr']:g}"
            f"{'' if c['lr_schedule'] == 'constant' else '_' + c['lr_schedule']}"
            f"_T{c['steps']}_tok{c['max_new_tokens']}_seed{c['seed']}")
    return name + get_selection(c["selection"]).suffix(c)


def method_label(cfg):
    c = full_cfg(cfg)
    return get_selection(c["selection"]).label(c)


def short_label(cfg):
    c = full_cfg(cfg)
    return f"{get_selection(c['selection']).short(c)}/r{c['rank']}/s{c['seed']}"


def lr_at(cfg, step):
    if cfg["lr_schedule"] == "constant":
        return cfg["lr"]
    if cfg["lr_schedule"] == "cosine":
        return cfg["lr"] * 0.5 * (1 + math.cos(math.pi * (step - 1) / cfg["steps"]))
    raise ValueError(f"unknown lr_schedule {cfg['lr_schedule']!r}")
