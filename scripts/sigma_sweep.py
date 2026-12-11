"""Step 3 / Experiment A: the sigma window. No training.

For every sigma, a population of perturbed models answers the same fixed prompts, once with plain EGGROLL noise and
once per alpha with safe mutation scaling. Every configuration uses the SAME random directions, so only the per-layer
scale differs. Each finished (configuration, sigma) cell is saved immediately; re-running resumes where it stopped.

The question: can safe scaling use a larger sigma before the population breaks, and does it get more reproducible
signal for the same damage?"""

import json
import os
import time
from dataclasses import dataclass

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, HfArgumentParser

from egg.data import load_gsm8k
from egg.es import LowRankNoise, linear_layers
from egg.patches import qwen3_5
from egg.rewards import numeric_match
from egg.rollout import Generator
from egg.sms import (SafeLowRankPerturbation, SensitivityProbe, SMSConfig, column_summary, compute_multipliers,
                     get_column_scales, get_sensitivities, probe_prompts, sweep_metrics)

OOM = getattr(torch, "OutOfMemoryError", torch.cuda.OutOfMemoryError)


@dataclass
class Args:
    model: str = "Qwen/Qwen3.5-4B"
    sigmas: str = "1e-3,1.5e-3,2e-3,3e-3,4e-3"
    alphas: str = "0.5,1.0"  # safe-scaling strengths to compare against the baseline
    col_alphas: str = ""  # adds "smscol_a<a>": layer multipliers (alpha a) + column scaling (alpha a), e.g. "0.5"
    col_only_alphas: str = ""  # adds "col_a<a>": column scaling alone, no layer multipliers
    population: int = 32
    rank: int = 1
    n_prompts: int = 32
    max_new_tokens: int = 256
    gen_batch: int = 128  # max rows per generate() call; halved automatically if the GPU runs out of memory
    seed: int = 0
    out: str = "logs/sigma_sweep.json"


class Scorer:
    """Rewards [repeats, P] for `repeats` copies of the prompts, generated in groups of prompts so that every call
    holds all members (the perturbation hook needs rows grouped by member)."""

    def __init__(self, model, tok, ids, answers, max_new_tokens, gen_batch):
        self.generate, self.ids, self.answers, self.gen_batch = Generator(model, tok, max_new_tokens), ids, answers, gen_batch

    def __call__(self, repeats):
        while True:
            per = max(1, self.gen_batch // repeats)
            try:
                parts = []
                for s in range(0, len(self.ids), per):
                    text = self.generate(self.ids[s:s + per] * repeats)
                    parts.append(torch.tensor(numeric_match(text, answer=self.answers[s:s + per] * repeats)).view(repeats, -1))
                return torch.cat(parts, 1)
            except OOM:
                if per == 1:
                    raise
                self.gen_batch = max(repeats, self.gen_batch // 2)
                torch.cuda.empty_cache()
                print(f"[sweep] out of GPU memory, retrying with gen_batch={self.gen_batch}", flush=True)


def main():
    args, cfg = HfArgumentParser((Args, SMSConfig)).parse_args_into_dataclasses()
    sigmas = [float(x) for x in args.sigmas.split(",")]
    alphas = [float(x) for x in args.alphas.split(",") if x.strip()]
    qwen3_5.apply()
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).cuda().eval()
    layers = linear_layers(model)
    by_module = {m: n for n, m in model.named_modules()}
    names = [by_module[l] for l in layers]
    numel = torch.tensor([float(l.weight.numel()) for l in layers])

    train = load_gsm8k(tok, "train")
    pool = train.select(range(len(train) - 64))  # the tail is reserved for the probe
    rows = pool.shuffle(seed=1234).select(range(args.n_prompts))  # fixed prompts, independent of --seed
    ids, answers = [list(x) for x in rows["input_ids"]], list(rows["answer"])

    probe = SensitivityProbe(model, tok, layers, probe_prompts(train, cfg.probe_prompts), sigma=cfg.probe_sigma,
                             pop=cfg.probe_pop, rank=cfg.probe_rank, last_k=cfg.probe_last_k, seed=cfg.probe_seed)
    sens, source = get_sensitivities(probe, names, cfg.sens_cache)
    print(f"[sweep] {len(layers)} layers, sensitivities from {source}", flush=True)

    setup = {"model": args.model, "sigmas": sigmas, "population": args.population, "rank": args.rank,
             "n_prompts": args.n_prompts, "max_new_tokens": args.max_new_tokens, "seed": args.seed,
             "clip": [cfg.clip_lo, cfg.clip_hi]}
    res = {"setup": setup, "r0": None, "cells": {}}
    if os.path.exists(args.out):
        with open(args.out) as f:
            old = json.load(f)
        if {k: v for k, v in old["setup"].items() if k != "sigmas"} == {k: v for k, v in setup.items() if k != "sigmas"}:
            res["r0"], res["cells"] = old["r0"], old["cells"]
            print(f"[sweep] resuming: {len(res['cells'])} cells already done", flush=True)
        else:
            print(f"[sweep] {args.out} is from a different setup and will be overwritten", flush=True)

    def save():
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out + ".tmp", "w") as f:
            json.dump(res, f)
        os.replace(args.out + ".tmp", args.out)

    score = Scorer(model, tok, ids, answers, args.max_new_tokens, args.gen_batch)
    if res["r0"] is None:
        res["r0"] = score(1)[0].tolist()
        save()
    r0 = torch.tensor(res["r0"])
    print(f"[sweep] unperturbed accuracy on the {args.n_prompts} sweep prompts: {r0.mean():.3f}", flush=True)

    floats = lambda txt: [float(x) for x in txt.split(",") if x.strip()]
    # (name, layer alpha or None, column alpha or None)
    configs = ([("base", None, None)] + [(f"sms_a{a:g}", a, None) for a in alphas]
               + [(f"smscol_a{a:g}", a, a) for a in floats(args.col_alphas)]
               + [(f"col_a{a:g}", None, a) for a in floats(args.col_only_alphas)])
    dtype = next(model.parameters()).dtype
    for name, alpha, col_alpha in configs:
        mult = {} if alpha is None else {l: m.item() for l, m in zip(
            layers, compute_multipliers(sens, numel, alpha, (cfg.clip_lo, cfg.clip_hi)))}
        cols = {}
        if col_alpha is not None:
            cols, source = get_column_scales(model, layers, names, probe.input_ids, col_alpha,
                                             (cfg.clip_lo, cfg.clip_hi), cfg.col_cache)
            print(f"[sweep] {name}: {column_summary(cols, source)}", flush=True)
        for sigma in sigmas:
            key = f"{name}|{sigma:g}"
            if key not in res["cells"]:
                t0 = time.time()
                pert = SafeLowRankPerturbation(layers, sigma, args.rank)
                pert.mult, pert.col = mult, cols
                noise = LowRankNoise(args.population, args.rank, args.seed, dtype)  # same directions in every cell
                pert.set({l: noise.sample(l) for l in layers})
                try:
                    R = score(args.population)
                finally:
                    pert.remove()
                res["cells"][key] = {"config": name, "alpha": alpha, "col_alpha": col_alpha, "sigma": sigma, "R": R.tolist(),
                                     "minutes": (time.time() - t0) / 60}
                save()
            cell = res["cells"][key]
            m = sweep_metrics(torch.tensor(cell["R"]), r0)
            print(f"[sweep] {name:9s} sigma={sigma:<7g} population accuracy {m['pop_acc']:.3f} (unperturbed {m['acc0']:.3f}) "
                  f"| collapsed members {m['collapse']:.0%} | broke {m['break_rate']:.1%} fixed {m['fix_rate']:.1%} "
                  f"| reliability {m['reliability']:+.2f} | {cell['minutes']:.1f} min", flush=True)
    print("[done]", flush=True)


if __name__ == "__main__":
    main()
