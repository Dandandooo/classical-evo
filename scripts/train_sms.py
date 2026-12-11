"""Experiment B. GSM8K training, baseline EGGROLL or EGGROLL + safe mutation scaling, selected with --mode base|sms.
Same data order and same noise seeds as scripts/train_gsm8k.py, so a base run and an sms run with the same --seed see
the same prompts and the same random directions. The last line of a completed run is "[done]"."""

from dataclasses import dataclass

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, HfArgumentParser

from egg import EggrollConfig
from egg.data import load_gsm8k
from egg.patches import qwen3_5
from egg.rewards import numeric_match
from egg.sms import ChunkedTrainer, SafeEggrollES, SMSConfig, probe_prompts
from egg.utils import reserve_gpu_memory


@dataclass
class ScriptArgs:
    model: str = "Qwen/Qwen3.5-4B"
    eval_size: int = 200
    display_reserve_gb: float = 0.0
    mode: str = "sms"  # "base" = plain EGGROLL, "sms" = safe mutation scaling
    gen_batch: int = 0  # max rows per generate() call while training; 0 = the whole population x prompts at once
    eval_out: str = ""  # JSON file for the per-question test rewards of every evaluation (for paired comparisons)


def main():
    script, config, sms = HfArgumentParser((ScriptArgs, EggrollConfig, SMSConfig)).parse_args_into_dataclasses()
    assert script.mode in ("base", "sms"), "--mode must be base or sms"
    reserve_gpu_memory(int(script.display_reserve_gb * 2**30))
    qwen3_5.apply()

    tok = AutoTokenizer.from_pretrained(script.model)
    model = AutoModelForCausalLM.from_pretrained(script.model, dtype=torch.bfloat16).cuda()
    train_all = load_gsm8k(tok, "train")
    train = train_all.shuffle(seed=config.seed)
    test = load_gsm8k(tok, "test").select(range(script.eval_size))
    print(f"[run] mode={script.mode} model={script.model} seed={config.seed} population={config.population} "
          f"prompts_per_step={config.prompts_per_step} sigma={config.sigma} lr={config.lr} steps={config.steps} "
          f"max_new_tokens={config.max_new_tokens} eval_size={script.eval_size}", flush=True)

    es = None  # None -> the trainer builds the plain EggrollES, exactly like the original script
    if script.mode == "sms":
        es = SafeEggrollES.from_config(model.eval(), tok, config, sms, probe_prompts(train_all, sms.probe_prompts))
        print(f"[sms] alpha={sms.alpha} clip=({sms.clip_lo},{sms.clip_hi}) scale_update={sms.scale_update} "
              f"refresh_every={sms.refresh_every} sens_cache={sms.sens_cache or '(none)'}", flush=True)
    ChunkedTrainer(model, tok, [numeric_match], config, train, test, es=es, gen_batch=script.gen_batch,
                   eval_out=script.eval_out).train()
    print("[done]", flush=True)


if __name__ == "__main__":
    main()
