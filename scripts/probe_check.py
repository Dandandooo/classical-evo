"""Step 2. Runs the sensitivity probe, saves it to the cache every later run reuses, and checks whether it can be trusted:

  seed stability   the same probe with different noise should rank the layers the same way (rank correlation near 1)
  linearity        sensitivity is "output change / sigma", so it should not depend on sigma. If the least sensitive
                   layers look MUCH less sensitive at 2x and 4x sigma, their value at 1x was bfloat16 rounding noise
                   (a floor), and the true spread between layers is larger than measured
  after scaling    with the multipliers applied, every layer should move the output by about the same amount

Costs 5 probes (one forward pass per layer each)."""

import json
import os
import time
from dataclasses import dataclass

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, HfArgumentParser

from egg.data import load_gsm8k
from egg.es import linear_layers
from egg.patches import qwen3_5
from egg.sms import SensitivityProbe, SMSConfig, compute_multipliers, get_sensitivities, probe_prompts


@dataclass
class Args:
    model: str = "Qwen/Qwen3.5-4B"
    out: str = "logs/probe_check.json"


def spearman(a, b):
    rank = lambda x: x.argsort().argsort().double()
    return torch.corrcoef(torch.stack([rank(a), rank(b)]))[0, 1].item()


def main():
    args, cfg = HfArgumentParser((Args, SMSConfig)).parse_args_into_dataclasses()
    qwen3_5.apply()
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).cuda().eval()
    layers = linear_layers(model)
    by_module = {m: n for n, m in model.named_modules()}
    names = [by_module[l] for l in layers]
    numel = torch.tensor([float(l.weight.numel()) for l in layers])
    probe = SensitivityProbe(model, tok, layers, probe_prompts(load_gsm8k(tok, "train"), cfg.probe_prompts),
                             sigma=cfg.probe_sigma, pop=cfg.probe_pop, rank=cfg.probe_rank, last_k=cfg.probe_last_k,
                             seed=cfg.probe_seed)

    t0 = time.time()
    sens, source = get_sensitivities(probe, names, cfg.sens_cache)
    print(f"[probe] {len(layers)} layers, sensitivities from {source} ({time.time() - t0:.0f}s)", flush=True)
    other = probe.estimate(seed=cfg.probe_seed + 1)
    x2, x4 = probe.estimate(sigma=2 * cfg.probe_sigma), probe.estimate(sigma=4 * cfg.probe_sigma)
    mult = compute_multipliers(sens, numel, cfg.alpha, (cfg.clip_lo, cfg.clip_hi))
    scaled = probe.estimate(mult={l: m.item() for l, m in zip(layers, mult)})  # change per sigma at m_l * sigma

    order = sens.argsort()
    tenth = max(1, len(layers) // 10)
    low, high = order[:tenth], order[-tenth:]
    med = lambda x: x.median().item()
    res = {
        "model": args.model, "config": {k: getattr(cfg, k) for k in cfg.__dataclass_fields__},
        "names": names, "numel": numel.tolist(), "sens": sens.tolist(), "sens_other_seed": other.tolist(),
        "sens_2x": x2.tolist(), "sens_4x": x4.tolist(), "mult": mult.tolist(), "sens_scaled": scaled.tolist(),
        "spread": (sens.max() / sens.min()).item(), "spread_scaled": (scaled.max() / scaled.min()).item(),
        "seed_rank_corr": spearman(sens, other), "depth_rank_corr": spearman(torch.arange(len(layers)).double(), sens),
        "ratio_2x": {"all": med(x2 / sens), "least": med((x2 / sens)[low]), "most": med((x2 / sens)[high])},
        "ratio_4x": {"all": med(x4 / sens), "least": med((x4 / sens)[low]), "most": med((x4 / sens)[high])},
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f)

    r2, r4 = res["ratio_2x"], res["ratio_4x"]
    print(f"[probe] spread between layers (max/min sensitivity): {res['spread']:.1f}x", flush=True)
    print(f"[probe] seed stability: rank correlation between two probe seeds = {res['seed_rank_corr']:.2f} "
          f"({'good' if res['seed_rank_corr'] > 0.9 else 'usable' if res['seed_rank_corr'] > 0.7 else 'noisy: raise --probe_prompts / --probe_pop'})",
          flush=True)
    print(f"[probe] depth trend: rank correlation between layer position and sensitivity = {res['depth_rank_corr']:+.2f} "
          f"(negative = later layers are less sensitive)", flush=True)
    print(f"[probe] linearity, median sensitivity relative to 1x sigma (1.00 = perfectly linear):", flush=True)
    print(f"[probe]    2x sigma: all layers {r2['all']:.2f} | least sensitive 10% {r2['least']:.2f} | most sensitive 10% {r2['most']:.2f}", flush=True)
    print(f"[probe]    4x sigma: all layers {r4['all']:.2f} | least sensitive 10% {r4['least']:.2f} | most sensitive 10% {r4['most']:.2f}", flush=True)
    if r4["least"] < 0.6:
        print(f"[probe]    -> the least sensitive layers sit on a rounding floor: their true sensitivity is roughly "
              f"{1 / r4['least']:.1f}x lower than measured, so the real spread is larger than {res['spread']:.0f}x. "
              f"The multipliers for those layers are conservative (too small), not unsafe.", flush=True)
    else:
        print("[probe]    -> no rounding floor: the least sensitive layers are measured reliably.", flush=True)
    if r4["most"] < 0.6:
        print("[probe]    -> the most sensitive layers saturate at 4x sigma: their effect on the output stops growing "
              "in proportion, which is the non-linear regime where mutations break the model.", flush=True)
    print(f"[probe] after scaling (alpha={cfg.alpha}): spread of output change across layers {res['spread']:.1f}x -> "
          f"{res['spread_scaled']:.1f}x", flush=True)
    print("[done]", flush=True)


if __name__ == "__main__":
    main()
