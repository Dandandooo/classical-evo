"""Fitness shaping: how one step's rewards become the weights f_i of the EGGROLL update.

Every rule returns one standardized weight per population member (mean 0, standard deviation 1), or None when the
step carries no signal (then the update is skipped). Built in here:

    mean         z-scored mean 0/1 reward over the step's prompts (EGGROLL as published)
    mean_graded  z-scored mean graded reward (separates the effect of the reward from the effect of selection)
    shuffle      the mean-fitness weights handed to random members: same step size, no information (control)

Other rules register themselves with `register` (egglab.lexicase adds lexicase, mb_lexicase and eps_lexicase). A
rule that is not registered yet is looked up in PLUGIN_MODULES, so a results file that mentions it can still be
loaded and named wherever the module exists.
"""
import importlib
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

PLUGIN_MODULES = ("egglab.lexicase",)


def zscore(v):
    v = np.asarray(v, dtype=np.float64)
    s = v.std()
    return (v - v.mean()) / s if s > 1e-8 else None


@dataclass
class Selection:
    """A fitness-shaping rule.

    shape(Rb, Rg, cfg, state, rng, z_mean) -> (z, counts, diag): return either z (weights, or None to skip the
    step) or counts (selection counts, standardized by shape_fitness), plus extra diagnostics.
    init_state(cfg) -> dict: per-run state at the start of training (for example the current epsilon).
    after_validation(cfg, state, best_gain): called after every validation check with the best validation gain
    so far, so a rule can adapt (for example tighten epsilon).
    """
    name: str
    shape: Callable
    label: Callable[[dict], str]
    short: Callable[[dict], str]
    suffix: Callable[[dict], str] = lambda c: ""
    init_state: Callable[[dict], dict] = lambda c: {}
    after_validation: Optional[Callable[[dict, dict, float], None]] = None
    logs_eps: bool = False
    defaults: dict = field(default_factory=dict)


SELECTIONS = {}


def register(sel):
    SELECTIONS[sel.name] = sel
    return sel


def get_selection(name):
    if name not in SELECTIONS:
        for mod in PLUGIN_MODULES:
            try:
                importlib.import_module(mod)
            except ImportError:
                pass
    if name not in SELECTIONS:
        raise ValueError(f"unknown selection {name!r}; registered: {sorted(SELECTIONS)}")
    return SELECTIONS[name]


register(Selection("mean", lambda Rb, Rg, c, st, rng, z_mean: (z_mean, None, {}),
                   label=lambda c: "mean (EGGROLL)", short=lambda c: "mean"))
register(Selection("mean_graded", lambda Rb, Rg, c, st, rng, z_mean: (zscore(Rg.mean(1)), None, {}),
                   label=lambda c: "mean, graded reward", short=lambda c: "meanG"))
register(Selection("shuffle", lambda Rb, Rg, c, st, rng, z_mean: (None if z_mean is None else rng.permutation(z_mean), None, {}),
                   label=lambda c: "shuffle control", short=lambda c: "shuf"))


def shape_fitness(Rb, Rg, cfg, state, rng):
    """Rb: 0/1 correctness, Rg: graded reward, both (N members x M prompts).
    Returns (z per member, or None to skip the update; diagnostics)."""
    sel = get_selection(cfg["selection"])
    solved = Rb.max(0) > 0
    diag = {"unique_profiles": len({r.tobytes() for r in Rb}) / len(Rb),
            "solved_cases": float(solved.mean()),
            "split_cases": float((solved & (Rb.min(0) == 0)).mean()),
            "graded_split_cases": float((Rg.max(0) > Rg.min(0)).mean())}
    z_mean = zscore(Rb.mean(1))
    z, counts, extra = sel.shape(Rb, Rg, cfg, state, rng, z_mean)
    diag.update(extra)
    if counts is not None:
        z = zscore(counts)
        diag["lex_selected_frac"] = float((counts > 1e-9).mean())
        diag["lex_top_share"] = float(counts.max() / counts.sum())
    if z is not None:
        diag["informative_pairs"] = float((np.abs(z[0::2] - z[1::2]) > 1e-9).mean())
        if z_mean is not None:
            diag["corr_with_mean"] = float(np.corrcoef(z, z_mean)[0, 1])
    return z, diag
