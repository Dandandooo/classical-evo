"""Step 1. Is the unperturbed model scored fairly? Generates once with the largest token limit and scores the first
64, 128, ... tokens of the same completions (greedy decoding: a shorter limit is a prefix of a longer one).
If accuracy at the limit you train with is far below accuracy at a larger limit, answers are being cut off."""

import json
import os
from dataclasses import dataclass

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, HfArgumentParser

from egg.data import load_gsm8k
from egg.patches import qwen3_5
from egg.rewards import numeric_match


@dataclass
class Args:
    model: str = "Qwen/Qwen3.5-4B"
    eval_size: int = 200
    token_limits: str = "64,128,256,384"
    batch_size: int = 50
    out: str = "logs/sanity.json"


@torch.no_grad()
def main():
    (args,) = HfArgumentParser((Args,)).parse_args_into_dataclasses()
    limits = sorted(int(x) for x in args.token_limits.split(","))
    qwen3_5.apply()
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).cuda().eval()
    test = load_gsm8k(tok, "test").select(range(args.eval_size))

    stop = model.generation_config.eos_token_id
    stop = set(stop if isinstance(stop, (list, tuple)) else [stop]) | {tok.eos_token_id, tok.pad_token_id}
    stop = torch.tensor(sorted(s for s in stop if s is not None), device=model.device)

    rows = {t: {"correct": [], "finished": [], "length": []} for t in limits}
    samples = []
    for batch in test.iter(batch_size=args.batch_size):
        enc = tok.pad({"input_ids": batch["input_ids"]}, padding_side="left", return_tensors="pt").to(model.device)
        new = model.generate(**enc, max_new_tokens=limits[-1], do_sample=False)[:, enc.input_ids.shape[1]:]
        ended = torch.isin(new, stop)
        first_stop = torch.where(ended.any(1), ended.float().argmax(1), torch.full_like(new[:, 0], new.shape[1]))
        for t in limits:
            text = tok.batch_decode(new[:, :t], skip_special_tokens=True)
            rows[t]["correct"] += numeric_match(text, answer=batch["answer"])
            rows[t]["finished"] += (first_stop < t).tolist()
            rows[t]["length"] += first_stop.clamp(max=t).tolist()
        if not samples:
            full = tok.batch_decode(new, skip_special_tokens=True)
            samples = [{"answer": a, "completion": c} for a, c in zip(batch["answer"][:2], full[:2])]

    mean = lambda xs: sum(xs) / len(xs)
    summary = {t: {"accuracy": mean(r["correct"]), "cut_off": 1 - mean(r["finished"]), "mean_tokens": mean(r["length"])}
               for t, r in rows.items()}
    for t, s in summary.items():
        print(f"[sanity] max_new_tokens={t:4d}: accuracy {s['accuracy']:.3f} | answers cut off {s['cut_off']:.0%} "
              f"| mean completion length {s['mean_tokens']:.0f} tokens", flush=True)
    for s in samples:
        print(f"[sanity] sample (gold answer {s['answer']}): {s['completion']!r}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"model": args.model, "eval_size": args.eval_size, "limits": summary, "samples": samples}, f, indent=1)
    print("[done]", flush=True)


if __name__ == "__main__":
    main()
