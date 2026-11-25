from dataclasses import dataclass

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, HfArgumentParser

from egg import EggrollConfig, EggrollTrainer
from egg.data import load_gsm8k
from egg.patches import qwen3_5
from egg.rewards import numeric_match
from egg.tracking import Tracker
from egg.utils import reserve_gpu_memory


@dataclass
class ScriptArgs:
    model: str = "Qwen/Qwen3.5-4B"
    eval_size: int = 64
    train_size: int = 0  # train on only the first this many (shuffled) problems, cycling; 0 uses all. A small fixed set
    # is the overfit check: the same prompts come back every train_size / prompts_per_step steps, so train_reward is
    # comparable across steps and must rise if ES is working at all
    display_reserve_gb: float = 2.0  # the GPU also drives the desktop; filling VRAM crashes the compositor
    gpu_mem_gb: float = 0.0  # if set, cap this process at this much VRAM instead (for several runs sharing the GPU)
    run_name: str | None = None  # directory under log_dir; defaults to a timestamp
    log_dir: str = "runs"


def main():
    script, config = HfArgumentParser((ScriptArgs, EggrollConfig)).parse_args_into_dataclasses()
    if script.gpu_mem_gb:
        torch.cuda.set_per_process_memory_fraction(script.gpu_mem_gb * 2**30 / torch.cuda.mem_get_info()[1])
    else:
        reserve_gpu_memory(int(script.display_reserve_gb * 2**30))
    qwen3_5.apply()

    tok = AutoTokenizer.from_pretrained(script.model)
    model = AutoModelForCausalLM.from_pretrained(script.model, dtype=torch.bfloat16).cuda()
    train = load_gsm8k(tok, "train").shuffle(seed=config.seed)
    if script.train_size:
        train = train.select(range(script.train_size))
    test = load_gsm8k(tok, "test").select(range(script.eval_size))

    with Tracker(script.log_dir, script.run_name, [script, config], ["train_reward", "test_reward"]) as tracker:
        print(f"logging to {tracker.dir}", flush=True)
        EggrollTrainer(model, tok, [numeric_match], config, train, test, tracker=tracker).train()
    print(f"peak VRAM allocated {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)


if __name__ == "__main__":
    main()
