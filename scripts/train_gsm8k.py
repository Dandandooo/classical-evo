from dataclasses import dataclass

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, HfArgumentParser

from egg import EggrollConfig, EggrollTrainer
from egg.data import load_gsm8k
from egg.patches import qwen3_5
from egg.rewards import numeric_match
from egg.utils import reserve_gpu_memory


@dataclass
class ScriptArgs:
    model: str = "Qwen/Qwen3.5-4B"
    eval_size: int = 64
    display_reserve_gb: float = 2.0  # the GPU also drives the desktop; filling VRAM crashes the compositor


def main():
    script, config = HfArgumentParser((ScriptArgs, EggrollConfig)).parse_args_into_dataclasses()
    reserve_gpu_memory(int(script.display_reserve_gb * 2**30))
    qwen3_5.apply()

    tok = AutoTokenizer.from_pretrained(script.model)
    model = AutoModelForCausalLM.from_pretrained(script.model, dtype=torch.bfloat16).cuda()
    train = load_gsm8k(tok, "train").shuffle(seed=config.seed)
    test = load_gsm8k(tok, "test").select(range(script.eval_size))

    EggrollTrainer(model, tok, [numeric_match], config, train, test).train()


if __name__ == "__main__":
    main()
